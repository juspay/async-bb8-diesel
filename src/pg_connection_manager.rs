//! A Postgres write-pool manager that keeps connections pinned to the primary
//! across a failover.
//!
//! [`PgConnectionManager::writer`] verifies each connection with
//! `pg_is_in_recovery()` on connect and on every checkout, rejecting a
//! read-only standby so bb8 reconnects to the primary. Postgres/Aurora only.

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
            // `ConnectionError` has no "wrong role" variant; `QueryBuilderError`
            // is the flat carrier that makes bb8 discard the connection.
            let error = ConnectionError::Query(diesel::result::Error::QueryBuilderError(
                "connection is on a read-only standby (pg_is_in_recovery() = true)".into(),
            ));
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

/// Appends `target_session_attrs=read-write` so libpq rejects a standby at
/// connect time. Only a `postgres(ql)://` URI is rewritten; a keyword/value
/// DSN, or a URI that already sets the parameter, is left unchanged.
fn with_read_write_session(database_url: String) -> String {
    let is_uri =
        database_url.starts_with("postgres://") || database_url.starts_with("postgresql://");
    if !is_uri || database_url.contains("target_session_attrs=read-write") {
        database_url
    } else if database_url.contains("target_session_attrs=") {
        tracing::warn!(
            "writer URL sets a non-read-write target_session_attrs; leaving it as-is, \
             but this conflicts with primary-failover enforcement"
        );
        database_url
    } else {
        let separator = if database_url.contains('?') { '&' } else { '?' };
        format!(
            "{}{}target_session_attrs=read-write",
            database_url, separator
        )
    }
}

/// A bb8 connection manager that distinguishes read pools from write pools.
///
/// Write pools additionally verify each connection is on the primary; read
/// pools behave exactly like [`ConnectionManager`].
pub enum PgConnectionManager<T> {
    Reader(ConnectionManager<T>),
    Writer(ConnectionManager<T>),
}

impl<T: Send + 'static> PgConnectionManager<T> {
    pub fn reader<S: Into<String>>(database_url: S) -> Self {
        tracing::info!("setting up a read pool connection manager");
        Self::Reader(ConnectionManager::new(database_url))
    }

    pub fn writer<S: Into<String>>(database_url: S) -> Self {
        tracing::info!("setting up a write pool connection manager");
        Self::Writer(ConnectionManager::new(with_read_write_session(
            database_url.into(),
        )))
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
