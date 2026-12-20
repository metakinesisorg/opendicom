use std::collections::HashMap;
use url::Url;

fn is_allowed_ai_endpoint(raw: &str) -> Result<Url, String> {
    let parsed = Url::parse(raw.trim()).map_err(|e| format!("Invalid URL: {e}"))?;
    match parsed.scheme() {
        "https" => Ok(parsed),
        "http" => match parsed.host_str() {
            Some("localhost") | Some("127.0.0.1") => Ok(parsed),
            _ => Err("HTTP endpoints are restricted to localhost or 127.0.0.1".to_string()),
        },
        _ => Err("Only https:// or http://localhost endpoints are permitted".to_string()),
    }
}

/// Native CORS-free HTTP relay for opt-in user-configured AI endpoints (Local Ollama, LM Studio, NVIDIA NIM).
#[tauri::command]
async fn proxy_ai_request(
    url: String,
    headers: HashMap<String, String>,
    body: String,
) -> Result<String, String> {
    let validated = is_allowed_ai_endpoint(&url)?;
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(90))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut req = client.post(validated).body(body);
    for (k, v) in headers {
        let lower = k.to_ascii_lowercase();
        if lower == "content-type" || lower == "authorization" || lower == "accept" {
            req = req.header(k, v);
        }
    }

    let resp = req.send().await.map_err(|e| format!("Request failed: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| format!("Read error: {e}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(200).collect();
        return Err(format!("Endpoint returned HTTP {}: {}", status.as_u16(), snippet));
    }
    Ok(text)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![proxy_ai_request])
        .run(tauri::generate_context!())
        .expect("error while running Kinesis DICOM desktop application");
}
