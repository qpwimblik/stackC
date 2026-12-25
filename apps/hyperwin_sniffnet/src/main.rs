//! Module containing the entry point of application execution.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::borrow::Cow;

use chart::types::traffic_chart::TrafficChart;
#[cfg(all(windows, debug_assertions))] // avoid unused_dependencies lint in debug builds
use gag as _;
use gui::pages::types::running_page::RunningPage;
use gui::sniffer::Sniffer;
use gui::styles::style_constants::FONT_SIZE_BODY;
use gui::styles::types::style_type::StyleType;
use iced::window::Position;
#[cfg(target_os = "linux")]
use iced::window::settings::PlatformSpecific;
use iced::{Font, Pixels, application, window};
use networking::types::data_representation::ByteMultiple;
use networking::types::info_traffic::InfoTraffic;
use networking::types::service::Service;
use sniffnet_packet_parser::Protocol;
use translations::types::language::Language;
use utils::formatted_strings::print_cli_welcome_message;

use crate::gui::sniffer::FONT_FAMILY_NAME;
use crate::gui::styles::style_constants::{ICONS_BYTES, SARASA_MONO_BYTES};
use crate::gui::types::conf::CONF;

mod chart;
mod cli;
mod countries;
mod gui;
mod hyperwin_bridge;
mod mmdb;
mod networking;
mod notifications;
mod report;
mod translations;
mod utils;

pub const SNIFFNET_LOWERCASE: &str = "sniffnet";
pub const SNIFFNET_TITLECASE: &str = "Sniffnet";

const WINDOW_ICON: &[u8] = include_bytes!("../resources/logos/raw/icon.png");

/// Entry point of application execution
///
/// It initializes variables and loads configuration parameters
pub fn main() -> iced::Result {
    let is_cli_only = std::env::args().any(|a| {
        matches!(
            a.as_str(),
            "--hyperwin-bench"
                | "--watch-report"
                | "--seal-pcap"
                | "--config-path"
                | "--restore-default"
                | "--version"
                | "-V"
                | "--help"
                | "-h"
        )
    });

    #[cfg(all(windows, not(debug_assertions)))]
    let _gag1: Option<gag::Redirect<std::fs::File>>;
    #[cfg(all(windows, not(debug_assertions)))]
    let _gag2: Option<gag::Redirect<std::fs::File>>;
    #[cfg(all(windows, not(debug_assertions)))]
    if !is_cli_only
        && let Some((gag1, gag2)) = utils::formatted_strings::redirect_stdout_stderr_to_file()
    {
        _gag1 = Some(gag1);
        _gag2 = Some(gag2);
    } else {
        _gag1 = None;
        _gag2 = None;
    }

    let conf = CONF.clone();
    let args = cli::Args::handle();
    let _ = is_cli_only;

    #[cfg(debug_assertions)]
    {
        // kill the main thread as soon as a secondary thread panics
        let orig_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic_info| {
            // invoke the default handler and exit the process
            orig_hook(panic_info);
            std::process::exit(1);
        }));
    }

    print_cli_welcome_message();

    let size = conf.window.size();
    let position = Position::Specific(conf.window.position());

    application(
        move || {
            let sniffer = Sniffer::new(conf.clone());
            sniffer.hyperwin.spawn_background_telemetry();
            (sniffer, args.get_boot_task_chain())
        },
        Sniffer::update,
        Sniffer::view,
    )
    .title(SNIFFNET_TITLECASE)
    .settings(iced::Settings {
        // id needed for Linux Wayland; should match StartupWMClass in .desktop file; see issue #292
        id: Some(String::from(SNIFFNET_LOWERCASE)),
        fonts: vec![Cow::Borrowed(SARASA_MONO_BYTES), Cow::Borrowed(ICONS_BYTES)],
        default_font: Font::with_name(FONT_FAMILY_NAME),
        default_text_size: Pixels(FONT_SIZE_BODY),
        antialiasing: true,
        vsync: true,
    })
    .window(window::Settings {
        size, // start size
        position,
        min_size: None, // Some(ConfigWindow::MIN_SIZE.to_size()), // min size allowed
        max_size: None,
        visible: true,
        resizable: true,
        decorations: true,
        transparent: false,
        icon: window::icon::from_file_data(WINDOW_ICON, None).ok(),
        #[cfg(target_os = "linux")]
        platform_specific: PlatformSpecific {
            application_id: String::from(SNIFFNET_LOWERCASE),
            ..PlatformSpecific::default()
        },
        exit_on_close_request: false,
        ..Default::default()
    })
    .subscription(Sniffer::subscription)
    .theme(Sniffer::theme)
    .scale_factor(Sniffer::scale_factor)
    .run()
}
