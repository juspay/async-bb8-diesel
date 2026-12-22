//! A Postgres write-pool manager that keeps connections pinned to the primary
//! across a failover.
//!
//! [`PgConnectionManager::writer`] verifies each connection with
//! `pg_is_in_recovery()` on connect and on every checkout, rejecting a
//! read-only standby so bb8 reconnects to the primary. Postgres only, and the
//! writer URL must resolve to a single host (a cluster-writer endpoint).

use crate::{Connection, ConnectionError, ConnectionManager};
use bb8::ManageConnection;
use diesel::r2d2::R2D2Connection;
use diesel::RunQueryDsl;

diesel::define_sql_function! {
    /// `true` on a standby/reader, `false` on the primary.
    fn pg_is_in_recovery() -> diesel::sql_types::Bool;
}

/// A diesel connection on the Postgres backend. Implemented for
/// [`diesel::PgConnection`] and any wrapper over it.
pub trait PgBackedConnection:
    R2D2Connection
    + diesel::Connection<Backend = diesel::pg::Pg>
    + diesel::connection::LoadConnection
    + Send
    + 'static
{
}

impl<T> PgBackedConnection for T where
    T: R2D2Connection
        + diesel::Connection<Backend = diesel::pg::Pg>
        + diesel::connection::LoadConnection
        + Send
        + 'static
{
}

fn ensure_primary<T>(conn: &mut T) -> Result<(), ConnectionError>
where
    T: PgBackedConnection,
{
    match diesel::select(pg_is_in_recovery()).get_result::<bool>(conn) {
        Ok(false) => Ok(()),
        Ok(true) => {
            // A dedicated variant (rather than smuggling the message through
            // `ConnectionError::Query`): bb8 discards the connection on any
            // `connect`/`is_valid` error, and callers can tell a standby
            // rejection apart from a genuine query failure.
            let error = ConnectionError::ReadOnlyStandby(
                "pg_is_in_recovery() = true: the connection is on a read-only standby".into(),
            );
            tracing::warn!(
                ?error,
                "discarding standby connection; bb8 will reconnect to the primary"
            );
            Err(error)
        }
        Err(error) => Err(ConnectionError::Query(error)),
    }
}

async fn ensure_primary_async<T>(conn: &Connection<T>) -> Result<(), ConnectionError>
where
    T: PgBackedConnection,
{
    let conn = Connection(conn.0.clone());
    tokio::task::spawn_blocking(move || ensure_primary(&mut *conn.inner()))
        .await
        .unwrap() // Propagate panics
}

/// Which role a [`PgConnectionManager`] serves. Lets a caller pick the pool
/// variant from config via [`PgConnectionManager::new`].
///
/// Defaults to [`Writer`](Self::Writer): an unset role yields the stricter
/// pool that rejects a standby, rather than silently serving writes to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PgConnectionRole {
    Reader,
    #[default]
    Writer,
}

/// A bb8 connection manager that distinguishes read pools from write pools.
///
/// Write pools additionally verify each connection is on the primary; read
/// pools behave exactly like [`ConnectionManager`].
pub enum PgConnectionManager<T> {
    Reader(ConnectionManager<T>),
    Writer(ConnectionManager<T>),
}

/// [`ConnectionManager`] does not implement `Debug`; report the variant only.
impl<T> std::fmt::Debug for PgConnectionManager<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reader(_) => f.write_str("PgConnectionManager::Reader"),
            Self::Writer(_) => f.write_str("PgConnectionManager::Writer"),
        }
    }
}

impl<T: Send + 'static> PgConnectionManager<T> {
    pub fn new<S: Into<String>>(database_url: S, role: PgConnectionRole) -> Self {
        match role {
            PgConnectionRole::Reader => {
                tracing::info!("setting up a read pool connection manager");
                Self::Reader(ConnectionManager::new(database_url))
            }
            PgConnectionRole::Writer => {
                tracing::info!("setting up a write pool connection manager");
                Self::Writer(ConnectionManager::new(database_url))
            }
        }
    }
}

impl<T> ManageConnection for PgConnectionManager<T>
where
    T: PgBackedConnection,
{
    type Connection = Connection<T>;
    type Error = ConnectionError;

    async fn connect(&self) -> Result<Self::Connection, Self::Error> {
        match self {
            Self::Reader(manager) => manager.connect().await,
            Self::Writer(manager) => {
                let connection = manager.connect().await?;
                ensure_primary_async(&connection).await?;
                Ok(connection)
            }
        }
    }

    async fn is_valid(&self, conn: &mut Self::Connection) -> Result<(), Self::Error> {
        match self {
            Self::Reader(manager) => manager.is_valid(conn).await,
            // Proves liveness and writer-role in one round-trip, replacing the
            // default `SELECT 1`.
            Self::Writer(_) => ensure_primary_async(conn).await,
        }
    }

    fn has_broken(&self, conn: &mut Self::Connection) -> bool {
        match self {
            Self::Reader(manager) | Self::Writer(manager) => manager.has_broken(conn),
        }
    }
}
