//! Image Example - Demonstrates GPU-accelerated image processing
//!
//! This example showcases:
//! - `Image` - GPU-accelerated image display from pixel data
//! - `Photo` - Async image loading from URL with GPU filters
//! - `filtrate` - GPU filter effects (blur, brightness, saturation, etc.)
//! - Interactive blur control with Slider (real-time updates)
//! - Custom URL loading with TextField and Button

use waterui::Url;
use waterui::app::App;
use waterui::graphics::FilterViewExt;
use waterui::media::Photo;
use waterui::media::photo::PhotoEvent;
use waterui::prelude::slider::slider;
use waterui::prelude::*;
use waterui::preview;
use waterui_image::{ContentMode, Image};

// Note: filtrate is re-exported through waterui::media as Filter

/// Generate a colorful test pattern (RGBA pixels)
fn generate_test_pattern(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);

    for y in 0..height {
        for x in 0..width {
            // Create a gradient pattern
            let r = ((x as f32 / width as f32) * 255.0) as u8;
            let g = ((y as f32 / height as f32) * 255.0) as u8;
            let b = (((x + y) as f32 / (width + height) as f32) * 255.0) as u8;
            let a = 255u8;

            pixels.push(r);
            pixels.push(g);
            pixels.push(b);
            pixels.push(a);
        }
    }

    pixels
}

/// Section showing Image with no filters
fn original_image_section() -> impl View {
    let pixels = generate_test_pattern(200, 150);

    vstack((
        text("Original Image").headline(),
        "No filters applied",
        Image::new(pixels, 200, 150),
    ))
    .padding()
}

/// Section showing Photo loading from URL with interactive blur control
fn photo_section() -> impl View {
    let blur_value = Binding::container(2.0_f64);
    let status_message: Binding<String> = Binding::container(String::from("Loading..."));

    // Photo with reactive blur - blur updates in real-time as slider moves
    let photo = Photo::new("https://picsum.photos/200/150")
        .on_event({
            let status = status_message.clone();
            move |event| match event {
                PhotoEvent::Loaded => status.set(String::from("Loaded successfully")),
                PhotoEvent::Error(msg) => status.set(format!("Error: {msg}")),
                other => status.set(format!("{other:?}")),
            }
        })
        .blur(blur_value.clone()); // Pass binding for reactive blur

    vstack((
        text("Photo from URL").headline(),
        text!("{status_message}").subheadline(),
        photo,
        hstack((
            text("Blur:"),
            slider("Blur radius", &blur_value)
                .range(0.0..=10.0)
                .hide_label(),
            text!("{blur_value:.1}"),
        )),
    ))
    .padding()
}

/// Section with custom URL input and load button
fn custom_url_section() -> impl View {
    let url_input: Binding<Str> = Binding::container(Str::from("https://picsum.photos/300/200"));
    let blur_value = Binding::container(0.0_f64);
    let status_message: Binding<String> =
        Binding::container(String::from("Enter a URL and click Load"));
    let (handler, photo_view) = Dynamic::<AnyView>::new();

    // Set initial placeholder
    handler.set(AnyView::new(text("No image loaded yet").foreground(Grey)));

    vstack((
        text("Custom URL Loader").headline(),
        "Load any image from the web (blur updates in real-time)",
        hstack((
            TextField::new("Image URL", &url_input)
                .hide_label()
                .prompt("Enter image URL"),
            button("Load")
                .bordered_prominent()
                .action(
                    |State(url): State<Binding<Str>>,
                     State(blur): State<Binding<f64>>,
                     State(status): State<Binding<String>>,
                     State(handler): State<DynamicHandler<AnyView>>| {
                        let url_str = url.snapshot();
                        if url_str.is_empty() {
                            status.set(String::from("Please enter a URL"));
                            return;
                        }
                        // User input must parse explicitly: a malformed
                        // address is reported here instead of silently
                        // reaching the image loader as a local path.
                        let parsed: Url = match url_str.as_str().parse() {
                            Ok(parsed) => parsed,
                            Err(error) => {
                                status.set(format!("Invalid URL: {error}"));
                                return;
                            }
                        };
                        status.set(String::from("Loading..."));
                        // Pass blur binding for reactive updates
                        let photo = Photo::new(parsed)
                            .on_event({
                                let status = status.clone();
                                move |event| match event {
                                    PhotoEvent::Loaded => {
                                        status.set(String::from("Loaded successfully"))
                                    }
                                    PhotoEvent::Error(msg) => status.set(format!("Error: {msg}")),
                                    other => status.set(format!("{other:?}")),
                                }
                            })
                            .blur(blur.clone());
                        handler.set(AnyView::new(photo));
                    },
                )
                .state(&url_input)
                .state(&blur_value)
                .state(&status_message)
                .state(&handler),
        )),
        text!("{status_message}").subheadline(),
        photo_view,
        hstack((
            text("Blur:"),
            slider("Blur radius", &blur_value)
                .range(0.0..=20.0)
                .hide_label(),
            text!("{blur_value:.1}"),
        )),
    ))
    .padding()
}

/// Four-quarter wide test image for demonstrating content-mode placement.
fn content_mode_source() -> Image {
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 32;
    let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let quarter = x * 4 / WIDTH;
            let border = x < 2 || y < 2 || x >= WIDTH - 2 || y >= HEIGHT - 2;
            let colour = if border {
                [0, 0, 0, 255]
            } else if x < 8 && y < 8 {
                [255, 0, 255, 255]
            } else {
                match quarter {
                    0 => [255, 0, 0, 255],
                    1 => [0, 255, 0, 255],
                    2 => [0, 0, 255, 255],
                    _ => [255, 255, 255, 255],
                }
            };
            pixels.extend_from_slice(&colour);
        }
    }
    Image::new(pixels, WIDTH, HEIGHT)
}

#[preview(width = 256, height = 256)]
fn image_stretch() -> impl View {
    content_mode_source().resizable().size(256.0, 256.0)
}

#[preview(width = 256, height = 256)]
fn image_fit() -> impl View {
    content_mode_source()
        .resizable()
        .content_mode(ContentMode::Fit)
        .size(256.0, 256.0)
}

#[preview(width = 256, height = 256)]
fn image_fill() -> impl View {
    content_mode_source()
        .resizable()
        .content_mode(ContentMode::Fill)
        .size(256.0, 256.0)
}

#[preview]
fn image_preview() -> impl View {
    let blur_value = Binding::container(2.0_f64);

    scroll(
        vstack((
            text("GPU Image Processing").title(),
            "Static image preview for Hydrolysis perf",
            Divider,
            text("Image Test").headline(),
            original_image_section(),
            Divider,
            text("Static Photo Filter Preview").headline(),
            vstack((
                text("Generated image data; no network Photo load in preview").subheadline(),
                Image::new(generate_test_pattern(200, 150), 200, 150),
                hstack((
                    text("Blur:"),
                    slider("Blur radius", &blur_value)
                        .range(0.0..=10.0)
                        .hide_label(),
                    text!("{blur_value:.1}"),
                )),
            ))
            .padding(),
        ))
        .padding(),
    )
}

/// Root view: GPU image-processing showcase.
pub fn demo() -> impl View {
    scroll(
        vstack((
            // Header
            text("GPU Image Processing").title(),
            "Demonstrating filtrate GPU filters on Image and Photo",
            Divider,
            // Simple test - just one Image
            text("Image Test").headline(),
            original_image_section(),
            Divider,
            // Photo test with interactive blur
            text("Photo Test").headline(),
            photo_section(),
            Divider,
            // Custom URL loader
            custom_url_section(),
        ))
        .padding(),
    )
}

pub fn app(env: Environment) -> App<impl Windows> {
    App::new(env).window(Window::new("", demo))
}
