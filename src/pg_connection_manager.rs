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
use std::ops::Range;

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

/// The connection parameter, and the value it must have, for libpq to refuse
/// a read-only standby at connect time.
const TARGET_SESSION_ATTRS: &str = "target_session_attrs";
const READ_WRITE: &str = "read-write";
const READ_WRITE_PARAM: &str = "target_session_attrs=read-write";

/// Appends or enforces `target_session_attrs=read-write` on a writer URL so
/// libpq refuses to connect to a read-only standby in the first place.
///
/// Both `postgres(ql)://` URIs and keyword/value DSNs are handled. An
/// existing `target_session_attrs` that does not already demand a read-write
/// session is overridden (with a warning): a writer pool must not keep
/// choosing a standby.
fn with_read_write_session(database_url: String) -> String {
    if uri_prefix_len(&database_url).is_some() {
        with_read_write_session_uri(database_url)
    } else {
        with_read_write_session_keyword_dsn(database_url)
    }
}

/// Returns the length of the `postgres(ql)://` prefix of `url`, if any.
fn uri_prefix_len(url: &str) -> Option<usize> {
    if url.starts_with("postgresql://") {
        Some("postgresql://".len())
    } else if url.starts_with("postgres://") {
        Some("postgres://".len())
    } else {
        None
    }
}

/// Returns the byte index of the `?` that starts the URI query string, if
/// any.
///
/// Mirrors libpq's URI parser (`conninfo_uri_parse_options`): the userinfo
/// (`user[:password]@`) is terminated by the first `@` or `/` — so a literal
/// `?` is legal inside a password — and every scan after the authority stops
/// at `?`. The query therefore starts at the first `?` following the userinfo
/// (or following the prefix, if there is no userinfo).
fn uri_query_start(url: &str) -> Option<usize> {
    let bytes = url.as_bytes();
    let authority = uri_prefix_len(url)?;
    let mut i = authority;

    // Userinfo lookahead: stop at `@` (userinfo present) or `/` (none).
    while i < bytes.len() && bytes[i] != b'@' && bytes[i] != b'/' {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'@' {
        i += 1;
    } else {
        i = authority;
    }

    // Everything from here on (host list, port, dbname) is terminated by `?`.
    while i < bytes.len() && bytes[i] != b'?' {
        i += 1;
    }

    if i < bytes.len() {
        Some(i)
    } else {
        None
    }
}

fn with_read_write_session_uri(database_url: String) -> String {
    let query_start = match uri_query_start(&database_url) {
        Some(query_start) => query_start,
        // No query string: start one.
        None => return format!("{database_url}?{READ_WRITE_PARAM}"),
    };
    let (base, query) = database_url.split_at(query_start);
    let query = &query[1..]; // Drop the '?'.

    // Match parameters the way libpq does — on the exact key, never by
    // substring, so values (e.g. an `application_name`) cannot be mistaken
    // for the parameter itself. A percent-encoded key
    // (`target%5Fsession%5Fattrs`) is not recognized, but appending a
    // duplicate is benign: libpq applies repeated parameters last-wins.
    let mut params: Vec<&str> = query.split('&').collect();
    let existing = params.iter().enumerate().find_map(|(index, param)| {
        param
            .split_once('=')
            .and_then(|(key, value)| (key == TARGET_SESSION_ATTRS).then_some((index, value)))
    });

    match existing {
        // Already demanding a read-write session: nothing to do.
        Some((_, value)) if value == READ_WRITE => database_url,
        // A conflicting value: a writer pool must not keep choosing a
        // standby, so replace it.
        Some((index, value)) => {
            tracing::warn!(
                value,
                "writer URL sets target_session_attrs to a non-read-write value; \
                 overriding to read-write"
            );
            params[index] = READ_WRITE_PARAM;
            format!("{base}?{}", params.join("&"))
        }
        // No such parameter: append one. Never produce an empty query
        // segment: libpq rejects e.g. `...?&target_session_attrs=read-write`
        // with "missing key/value separator" (same for a trailing `&`).
        None => {
            let separator = if query.is_empty() || query.ends_with('&') {
                ""
            } else {
                "&"
            };
            format!("{base}?{query}{separator}{READ_WRITE_PARAM}")
        }
    }
}

/// A `keyword = value` assignment found in a keyword/value DSN.
struct DsnParam<'a> {
    /// The value, with any surrounding quotes stripped.
    value: &'a str,
    /// The byte span of the whole assignment in the DSN.
    span: Range<usize>,
}

/// Finds the `keyword = value` assignment for `key` in a keyword/value DSN,
/// mirroring libpq's `conninfo_parse`: tokens are separated by whitespace,
/// whitespace is allowed around `=`, and values may be single-quoted (in
/// which case they may contain whitespace and `\'`/`\\` escapes).
///
/// Returns `None` if the DSN is malformed (libpq would reject it outright)
/// or has no such assignment.
fn find_keyword_dsn_param<'a>(dsn: &'a str, key: &str) -> Option<DsnParam<'a>> {
    fn is_space(b: u8) -> bool {
        b == b' ' || b == b'\t' || b == b'\n' || b == b'\x0b' || b == b'\x0c' || b == b'\r'
    }

    let bytes = dsn.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Skip blanks before the parameter name.
        while i < bytes.len() && is_space(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        // Read the parameter name: up to `=` or whitespace.
        let name_start = i;
        while i < bytes.len() && !is_space(bytes[i]) && bytes[i] != b'=' {
            i += 1;
        }
        let name = &dsn[name_start..i];

        // Skip blanks between the name and the `=`.
        while i < bytes.len() && is_space(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            // Malformed: libpq rejects this DSN outright
            // ("missing \"=\" after ... in connection info string").
            return None;
        }
        i += 1; // Consume the `=`.

        // Skip blanks after the `=`.
        while i < bytes.len() && is_space(bytes[i]) {
            i += 1;
        }

        // Read the value. Single-quoted values may contain whitespace.
        let value = if i < bytes.len() && bytes[i] == b'\'' {
            i += 1; // Opening quote.
            let value_start = i;
            while i < bytes.len() && bytes[i] != b'\'' {
                // Backslash escapes the next character.
                i += if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    2
                } else {
                    1
                };
            }
            if i >= bytes.len() {
                // Unterminated quote: libpq rejects this DSN outright.
                return None;
            }
            let value = &dsn[value_start..i];
            i += 1; // Closing quote.
            value
        } else {
            let value_start = i;
            while i < bytes.len() && !is_space(bytes[i]) {
                i += if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    2
                } else {
                    1
                };
            }
            &dsn[value_start..i]
        };

        if name == key {
            return Some(DsnParam {
                value,
                span: name_start..i,
            });
        }
    }
    None
}

fn with_read_write_session_keyword_dsn(database_url: String) -> String {
    match find_keyword_dsn_param(&database_url, TARGET_SESSION_ATTRS) {
        // Already demanding a read-write session: nothing to do.
        Some(DsnParam { value, .. }) if value == READ_WRITE => database_url,
        // A conflicting value: a writer pool must not keep choosing a
        // standby, so replace the assignment.
        Some(DsnParam { value, span }) => {
            tracing::warn!(
                value,
                "writer DSN sets target_session_attrs to a non-read-write value; \
                 overriding to read-write"
            );
            format!(
                "{}{READ_WRITE_PARAM}{}",
                &database_url[..span.start],
                &database_url[span.end..]
            )
        }
        // No such parameter: append one. A keyword DSN is
        // whitespace-separated, so this cannot disturb existing tokens.
        None => {
            if database_url.is_empty() {
                READ_WRITE_PARAM.to_string()
            } else {
                format!("{database_url} {READ_WRITE_PARAM}")
            }
        }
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

#[cfg(test)]
mod tests {
    use super::with_read_write_session;

    #[test]
    fn uri_without_query_appends_parameter() {
        assert_eq!(
            with_read_write_session("postgres://localhost/db".into()),
            "postgres://localhost/db?target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_with_query_appends_parameter() {
        assert_eq!(
            with_read_write_session("postgresql://localhost/db?sslmode=require".into()),
            "postgresql://localhost/db?sslmode=require&target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_without_path_with_query_appends_parameter() {
        assert_eq!(
            with_read_write_session("postgresql://host?connect_timeout=10".into()),
            "postgresql://host?connect_timeout=10&target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_multi_host_appends_parameter() {
        assert_eq!(
            with_read_write_session("postgres://standby,primary/db".into()),
            "postgres://standby,primary/db?target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_already_read_write_is_unchanged() {
        let url = "postgres://localhost/db?target_session_attrs=read-write";
        assert_eq!(with_read_write_session(url.into()), url);
    }

    #[test]
    fn uri_conflicting_value_is_overridden() {
        assert_eq!(
            with_read_write_session(
                "postgres://standby,primary/db?target_session_attrs=prefer-standby".into()
            ),
            "postgres://standby,primary/db?target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_conflicting_value_among_other_params_is_overridden() {
        assert_eq!(
            with_read_write_session(
                "postgres://h/db?sslmode=require&target_session_attrs=any&connect_timeout=5".into()
            ),
            "postgres://h/db?sslmode=require&target_session_attrs=read-write&connect_timeout=5"
        );
    }

    #[test]
    fn uri_empty_query_does_not_produce_empty_segment() {
        // libpq rejects `...?&k=v` ("missing key/value separator"), so the
        // result must not contain an empty first query segment.
        assert_eq!(
            with_read_write_session("postgresql://localhost/app?".into()),
            "postgresql://localhost/app?target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_trailing_ampersand_does_not_produce_empty_segment() {
        assert_eq!(
            with_read_write_session("postgres://h/db?a=1&".into()),
            "postgres://h/db?a=1&target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_question_mark_in_password_is_not_the_query() {
        // A literal '?' is legal in a URI password; the appended parameter
        // must not be swallowed into the database name.
        assert_eq!(
            with_read_write_session("postgres://u:p?w@h/db".into()),
            "postgres://u:p?w@h/db?target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_question_mark_in_password_with_query() {
        assert_eq!(
            with_read_write_session("postgres://u:p?w@h/db?x=1".into()),
            "postgres://u:p?w@h/db?x=1&target_session_attrs=read-write"
        );
    }

    #[test]
    fn uri_value_containing_the_parameter_name_is_not_a_false_positive() {
        // The value of another parameter merely *contains* the text; the
        // parameter itself is absent, so it must still be appended.
        assert_eq!(
            with_read_write_session(
                "postgres://h/db?application_name=target_session_attrs%3Dread-write".into()
            ),
            "postgres://h/db?application_name=target_session_attrs%3Dread-write\
             &target_session_attrs=read-write"
        );
    }

    #[test]
    fn keyword_dsn_appends_parameter() {
        assert_eq!(
            with_read_write_session("host=localhost dbname=app".into()),
            "host=localhost dbname=app target_session_attrs=read-write"
        );
    }

    #[test]
    fn keyword_dsn_multi_host_appends_parameter() {
        assert_eq!(
            with_read_write_session("host=standby,primary dbname=app".into()),
            "host=standby,primary dbname=app target_session_attrs=read-write"
        );
    }

    #[test]
    fn keyword_dsn_already_read_write_is_unchanged() {
        let dsn = "host=localhost target_session_attrs=read-write";
        assert_eq!(with_read_write_session(dsn.into()), dsn);
    }

    #[test]
    fn keyword_dsn_quoted_read_write_is_unchanged() {
        let dsn = "host=localhost target_session_attrs='read-write'";
        assert_eq!(with_read_write_session(dsn.into()), dsn);
    }

    #[test]
    fn keyword_dsn_conflicting_value_is_overridden() {
        assert_eq!(
            with_read_write_session(
                "host=standby,primary target_session_attrs=prefer-standby".into()
            ),
            "host=standby,primary target_session_attrs=read-write"
        );
    }

    #[test]
    fn keyword_dsn_conflicting_quoted_value_with_spaces_is_overridden() {
        assert_eq!(
            with_read_write_session("host=h target_session_attrs = 'prefer-standby'".into()),
            "host=h target_session_attrs=read-write"
        );
    }

    #[test]
    fn keyword_dsn_quoted_value_containing_whitespace_is_not_split() {
        assert_eq!(
            with_read_write_session("host=h application_name='my app'".into()),
            "host=h application_name='my app' target_session_attrs=read-write"
        );
    }

    #[test]
    fn empty_dsn_appends_parameter() {
        assert_eq!(
            with_read_write_session(String::new()),
            "target_session_attrs=read-write"
        );
    }
}
