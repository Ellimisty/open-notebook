mod ai;
mod app;
mod citations;
mod discovery;
mod i18n;
mod import;
mod legacy;
mod legacy_chat;
mod model;
mod podcast;
mod search;
mod store;

use app::OpenNotebookApp;
use egui::{FontData, FontDefinitions, FontFamily};
use store::Store;

/// egui's bundled fonts cover Latin, Greek and Cyrillic but not CJK or
/// Bengali. Scan well-known system font locations and append the first
/// usable face per script as a fallback in both font families, so the
/// translated interface renders in every supported language. egui falls
/// back through each family's font list per glyph, so appending is enough.
fn install_system_fonts(creation_context: &eframe::CreationContext<'_>) {
    // Grouped by script; the first file that exists and looks like a font
    // wins, avoiding loading several multi-megabyte CJK collections.
    const GROUPS: &[&[&str]] = &[
        // CJK — any one of these covers the unified ideographs used by the
        // Chinese and Japanese locales.
        &[
            "C:\\Windows\\Fonts\\msyh.ttc",
            "C:\\Windows\\Fonts\\meiryo.ttc",
            "C:\\Windows\\Fonts\\YuGothR.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Hiragino Sans.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ],
        // Bengali.
        &[
            "C:\\Windows\\Fonts\\Nirmala.ttc",
            "C:\\Windows\\Fonts\\Nirmala.ttf",
            "C:\\Windows\\Fonts\\NirmalaS.ttf",
            "/System/Library/Fonts/Supplemental/Bangla MN.ttc",
            "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansBengaliUI-Regular.ttf",
        ],
    ];
    let mut fonts = FontDefinitions::default();
    let mut installed = 0usize;
    for (group_index, group) in GROUPS.iter().enumerate() {
        for path in *group {
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            // Cheap validity check: sfnt magic or TrueType collection tag.
            let looks_like_font = bytes.len() > 4
                && matches!(
                    &bytes[..4],
                    [0x00, 0x01, 0x00, 0x00] | b"OTTO" | b"ttcf" | b"true"
                );
            if !looks_like_font {
                continue;
            }
            let name = format!("system-fallback-{group_index}");
            fonts
                .font_data
                .insert(name.clone(), FontData::from_owned(bytes).into());
            for family in [FontFamily::Proportional, FontFamily::Monospace] {
                fonts.families.entry(family).or_default().push(name.clone());
            }
            installed += 1;
            break;
        }
    }
    if installed > 0 {
        creation_context.egui_ctx.set_fonts(fonts);
    }
}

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
        Box::new(move |creation_context| {
            install_system_fonts(creation_context);
            Ok(Box::new(OpenNotebookApp::new(store)))
        }),
    )
}
