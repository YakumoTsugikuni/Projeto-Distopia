//! Casca desktop da Distopia: uma janela que acessa o servidor da Distopia.
//!
//! O aplicativo NÃO inicia o backend. Ele mostra a tela local de carregamento,
//! espera o servidor responder e navega para a interface servida por ele. Assim
//! há um servidor só (o do projeto, com o backend/.env), que pode ser iniciado no
//! login do Windows (servidor-no-login.ps1) ou à mão com `python -m app`.
//!
//! Endereço: DISTOPIA_SERVER_URL (ex.: https://distopia.minharede.local) ou, sem
//! ela, http://127.0.0.1:<DISTOPIA_PORT ou 8000>.

// Sem janela de console nas versões de release.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{TcpStream, ToSocketAddrs};
use std::thread;
use std::time::Duration;

use tauri::{Manager, Url, WebviewWindow};

const DEFAULT_PORT: u16 = 8000;
const RETRY_EVERY: Duration = Duration::from_secs(2);

fn main() {
    let server = server_url();

    tauri::Builder::default()
        // Abrir o aplicativo de novo apenas traz a janela existente para a frente.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .setup(move |app| {
            let window = app
                .get_webview_window("main")
                .expect("janela principal ausente");
            thread::spawn(move || connect(window, server));
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("falha ao iniciar o Distopia");
}

fn server_url() -> Result<Url, String> {
    let raw = std::env::var("DISTOPIA_SERVER_URL").unwrap_or_else(|_| {
        let port = std::env::var("DISTOPIA_PORT")
            .ok()
            .and_then(|value| value.parse::<u16>().ok())
            .unwrap_or(DEFAULT_PORT);
        format!("http://127.0.0.1:{port}/")
    });
    let url = Url::parse(raw.trim()).map_err(|error| format!("DISTOPIA_SERVER_URL inválida ({raw}): {error}"))?;
    match url.scheme() {
        "http" | "https" if url.host_str().is_some() => Ok(url),
        _ => Err(format!("DISTOPIA_SERVER_URL deve ser um endereço http(s): {raw}")),
    }
}

/// O servidor aceita conexões no host e na porta do endereço?
fn reachable(url: &Url) -> bool {
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return false;
    };
    let Ok(addresses) = (host, port).to_socket_addrs() else {
        return false;
    };
    addresses
        .into_iter()
        .any(|address| TcpStream::connect_timeout(&address, Duration::from_millis(500)).is_ok())
}

/// Espera o servidor (sem desistir) e leva a janela para a interface.
fn connect(window: WebviewWindow, server: Result<Url, String>) {
    let server = match server {
        Ok(url) => url,
        Err(message) => return show(&window, "showError", &message),
    };
    let mut warned = false;
    while !reachable(&server) {
        if !warned {
            show(&window, "showWaiting", server.as_str());
            warned = true;
        }
        thread::sleep(RETRY_EVERY);
    }
    // A interface pede a senha (ou a criação da primeira conta, só a partir deste PC).
    if let Err(error) = window.navigate(server) {
        show(&window, "showError", &format!("Falha ao abrir a interface: {error}"));
    }
}

/// Chama uma função da tela de carregamento (shell/index.html).
fn show(window: &WebviewWindow, function: &str, message: &str) {
    // Dá tempo de a tela de carregamento terminar de abrir.
    thread::sleep(Duration::from_millis(600));
    let argument = serde_json::to_string(message).unwrap_or_else(|_| "\"\"".into());
    let _ = window.eval(&format!("{function}({argument})"));
}
