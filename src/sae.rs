//! Stage 0 wrapper for the zero-crate SAE1 security, compression, SHA-256,
//! strict file-safety validation, and pure-Rust local SQLite engine.

pub const SC_SANDBOX_STRICT: bool = false;

include!("../selfhost/sae_runtime.rs");
include!("../selfhost/hypersat_runtime.rs");
include!("../selfhost/color3_runtime.rs");

#[cfg(test)]
mod tests {
    use super::sc_sae_rt::{check_rel_path_safe, sql_exec, sql_query};

    #[test]
    fn sae_rel_path_safety_and_unknown_where_delete_guard() {
        assert!(check_rel_path_safe(r"C:\Windows\evil.dll").is_err());
        assert!(check_rel_path_safe("/etc/passwd").is_err());
        assert!(check_rel_path_safe(r"..\x").is_err());
        assert!(check_rel_path_safe("CON.txt").is_err());
        assert!(check_rel_path_safe("nul").is_err());
        assert!(check_rel_path_safe("assets/icon.png").is_ok());

        let db = std::env::temp_dir().join(format!("stackc_sae_where_{}.db", std::process::id()));
        let db_s = db.to_string_lossy().into_owned();
        let _ = std::fs::remove_file(&db);
        assert_eq!(sql_exec(&db_s, "CREATE TABLE items (id INT, name TEXT)"), 1);
        assert_eq!(sql_exec(&db_s, "INSERT INTO items (id, name) VALUES (1, 'keep')"), 1);
        let _ = sql_exec(&db_s, "DELETE FROM items WHERE ???invalid_predicate???");
        let rows = sql_query(&db_s, "SELECT name FROM items");
        assert!(rows.contains("keep"), "unparseable WHERE deleted row: {rows:?}");
        let _ = std::fs::remove_file(&db);
    }
}
