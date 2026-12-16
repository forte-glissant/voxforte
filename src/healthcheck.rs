//! `voxforte healthcheck`: the container HEALTHCHECK, so the image needs no curl.

use std::time::Duration;

/// Ok when `GET http://127.0.0.1:<port>/health` answers with a success status.
pub async fn check(port: u16) -> anyhow::Result<()> {
    let res = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(4))
        .build()?
        .get(format!("http://127.0.0.1:{port}/health"))
        .send()
        .await?;
    anyhow::ensure!(
        res.status().is_success(),
        "health returned {}",
        res.status()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check;
    use axum::{Router, http::StatusCode, routing::get};

    async fn serve(status: StatusCode) -> u16 {
        let app = Router::new().route("/health", get(move || async move { status }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        port
    }

    #[tokio::test]
    async fn succeeds_on_200() {
        assert!(check(serve(StatusCode::OK).await).await.is_ok());
    }

    #[tokio::test]
    async fn fails_on_error_status() {
        assert!(
            check(serve(StatusCode::SERVICE_UNAVAILABLE).await)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn fails_when_nothing_listens() {
        // Bind then drop to get a port that is very likely closed.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert!(check(port).await.is_err());
    }
}
