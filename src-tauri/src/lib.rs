use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct DesktopAppInfo {
    pub name: &'static str,
    pub version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub runtime: &'static str,
}

/// Return native desktop runtime metadata for PandaLab diagnostics and Methods provenance.
#[tauri::command]
fn pandalab_app_info() -> DesktopAppInfo {
    DesktopAppInfo {
        name: "PandaLab",
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        runtime: "tauri-2",
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![pandalab_app_info])
        .run(tauri::generate_context!())
        .expect("error while running PandaLab desktop application");
}
