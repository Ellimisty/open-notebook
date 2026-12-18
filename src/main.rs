mod ai;
mod app;
mod citations;
mod discovery;
mod import;
mod legacy;
mod legacy_chat;
mod model;
mod podcast;
mod search;
mod store;

use app::OpenNotebookApp;
use store::Store;

fn main() -> eframe::Result<()> {
    let store = match Store::load() {
        Ok(store) => store,
        Err(error) => {
            eprintln!("Failed to load workspace: {error:#}");
            std::process::exit(1);
        }
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([980.0, 680.0])
            .with_title("Open Notebook Rust"),
        ..Default::default()
    };
    eframe::run_native(
        "Open Notebook Rust",
        options,
        Box::new(move |_creation_context| Ok(Box::new(OpenNotebookApp::new(store)))),
    )
}
