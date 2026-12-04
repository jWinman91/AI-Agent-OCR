//! Tauri host for AI-Agent-OCR.
//!
//! Responsibilities:
//! * spawn the bundled PyInstaller backend (onedir) on startup, passing the
//!   OS app-data directory via `AI_AGENT_OCR_APP_DATA` and a fixed `--port 8000`;
//! * poll the backend's `/ollama/dependency-status/` until it answers, then
//!   reveal the main window (so the user never sees a blank page);
//! * kill the backend when the app exits, so it never orphans.

use std::net::TcpListener;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, WindowEvent};

const BACKEND_PORT: u16 = 8000;
const READINESS_URL: &str = "http://127.0.0.1:8000/ollama/dependency-status/";
const READINESS_TIMEOUT: Duration = Duration::from_secs(120);

/// Holds the backend child process so it can be killed on exit.
struct BackendProcess(Mutex<Option<Child>>);

/// Resolve the bundled backend executable inside the app's resource dir.
///
/// The build script stages the PyInstaller onedir at
/// `resources/backend-dist/ai_agent_ocr_backend/`, so the entry executable
/// (and its sibling dylibs / bundled poppler) live together there.
fn backend_executable(app: &tauri::AppHandle) -> Result<std::path::PathBuf, String> {
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("cannot resolve resource dir: {e}"))?;

    let exe_name = if cfg!(windows) {
        "ai_agent_ocr_backend.exe"
    } else {
        "ai_agent_ocr_backend"
    };

    let candidate = resource_dir
        .join("backend-dist")
        .join("ai_agent_ocr_backend")
        .join(exe_name);

    if candidate.exists() {
        Ok(candidate)
    } else {
        Err(format!("backend executable not found at {candidate:?}"))
    }
}

/// Wait (briefly) until the backend port can be bound, so a fast relaunch does
/// not race a previous backend still releasing the port. Binding then dropping
/// the listener is the most reliable "is the port actually free?" check.
fn wait_for_port_free() {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        match TcpListener::bind(("127.0.0.1", BACKEND_PORT)) {
            Ok(listener) => {
                drop(listener);
                return;
            }
            Err(_) => std::thread::sleep(Duration::from_millis(200)),
        }
    }
    // Fall through after the deadline: spawn anyway and let the readiness poll
    // surface the problem rather than blocking startup indefinitely.
}

/// Spawn the backend, pointing it at the OS app-data directory.
fn spawn_backend(app: &tauri::AppHandle) -> Result<Child, String> {
    let exe = backend_executable(app)?;

    let app_data_dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("cannot resolve app data dir: {e}"))?;
    std::fs::create_dir_all(&app_data_dir)
        .map_err(|e| format!("cannot create app data dir: {e}"))?;

    // Avoid a bind race with a just-exited previous instance.
    wait_for_port_free();

    let mut command = Command::new(&exe);
    command
        .arg("--port")
        .arg(BACKEND_PORT.to_string())
        .env("AI_AGENT_OCR_APP_DATA", &app_data_dir);

    // Put the backend in its own process group so we can later kill the whole
    // group. The PyInstaller launcher spawns a Python child that actually holds
    // the port; killing only the launcher leaves that child running (the cause of
    // the occasional "port still in use" hang on relaunch).
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            command.pre_exec(|| {
                // New session + process group led by the backend.
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    command
        .spawn()
        .map_err(|e| format!("failed to start backend: {e}"))
}

/// One quick probe: is a backend already answering on the port?
fn backend_responding() -> bool {
    ureq::get(READINESS_URL)
        .timeout(Duration::from_secs(2))
        .call()
        .is_ok()
}

/// Block until the backend answers or the timeout elapses.
fn wait_for_backend() -> bool {
    let deadline = Instant::now() + READINESS_TIMEOUT;
    while Instant::now() < deadline {
        let ok = ureq::get(READINESS_URL)
            .timeout(Duration::from_secs(3))
            .call()
            .is_ok();
        if ok {
            return true;
        }
        std::thread::sleep(Duration::from_millis(400));
    }
    false
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_opener::init())
        .manage(BackendProcess(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();

            // If a backend from a previous run is still answering on the port,
            // reuse it instead of spawning a second one that cannot bind.
            if backend_responding() {
                eprintln!("[ai-agent-ocr] reusing backend already running on port {BACKEND_PORT}");
            } else {
                match spawn_backend(&handle) {
                    Ok(child) => {
                        let state = handle.state::<BackendProcess>();
                        *state.0.lock().unwrap() = Some(child);
                    }
                    Err(err) => {
                        eprintln!("[ai-agent-ocr] {err}");
                    }
                }
            }

            // Reveal the window only once the backend is reachable, on a
            // background thread so the UI event loop is not blocked.
            std::thread::spawn(move || {
                let ready = wait_for_backend();
                if !ready {
                    eprintln!(
                        "[ai-agent-ocr] backend did not become ready within {}s \
                         (is port {} already in use?)",
                        READINESS_TIMEOUT.as_secs(),
                        BACKEND_PORT
                    );
                }
                if let Some(window) = handle.get_webview_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            });

            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the window quits the whole app (the user's chosen behavior):
            // request exit so the backend is stopped and the process ends, rather
            // than leaving a hidden, window-less app that cannot be reopened.
            if let WindowEvent::CloseRequested { .. } = event {
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while running tauri application")
        .run(|app_handle, event| {
            match event {
                // Kill the backend both when exit is requested (Cmd+Q, menu) and
                // when the process is actually tearing down, so it never orphans.
                RunEvent::ExitRequested { .. } | RunEvent::Exit => {
                    kill_backend(app_handle);
                }
                _ => {}
            }
        });
}

/// Terminate the backend and its children if still running.
fn kill_backend(app: &tauri::AppHandle) {
    let state = app.state::<BackendProcess>();
    // Take the child out of the mutex and drop the lock guard before killing, so
    // no borrow of `state` outlives this binding.
    let child = state.0.lock().ok().and_then(|mut guard| guard.take());
    if let Some(mut child) = child {
        // Kill the whole process group first (backend launcher is the group
        // leader via setsid), so the PyInstaller Python child that holds the port
        // dies too — not just the launcher.
        #[cfg(unix)]
        unsafe {
            libc::killpg(child.id() as libc::pid_t, libc::SIGKILL);
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}
