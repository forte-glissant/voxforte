# Keputusan VoxForte

Keputusan yang sudah dikonfirmasi user (15 Des 2026). Bila bentrok dengan `prd.md`, file ini menang.

## D1. Cara menjalankan: image app + compose.yml
- PRD menulis `docker run` tunggal, tetapi aplikasi butuh pgvector.
- Diputuskan: satu image app (`forteglissant/voxforte`) plus `compose.yml` kecil (app + `pgvector/pgvector`).
- `compose.yml` dan perintah `docker compose up` dimuat di README Docker Hub, beserta daftar ENV dan port 8000.
- Pengaruh: `docker run` tunggal di PRD tidak lagi jadi satu-satunya cara; bukti uji pull memakai compose.

## D2. Audio: rekam di browser lalu REST
- Diputuskan mengikuti bagian Backend PRD, bukan fitur WebSocket Must-have.
- Browser merekam (tap to start/stop), lalu mengirim audio utuh lewat satu request REST.
- Teks jawaban tetap ditampilkan bertahap (streaming, mis. SSE) dan state dikirim sebagai event.
- Pengaruh: VAD dan barge-in tetap ditunda ke v1.1; kriteria "satu koneksi WebSocket" pada PRD dilonggarkan.

## D3. Pesan abstain mengikuti bahasa pertanyaan
- Catatan: PRD sebenarnya menulis pesan abstain dalam English ("That's outside my scope. Try asking something else."), bukan Indonesia.
- Diputuskan: pertanyaan English dijawab abstain English (teks PRD), pertanyaan Indonesia dijawab abstain Indonesia.
- Dua versi pesan disimpan sebagai konstanta tetap supaya bisa dites dengan `cargo test`. UI tetap English.

## D4. Tafsiran "Chatbot utama, RAG dan Speech sebagai tool"
- Satu agent Chat (rig + Claude) memegang semua percakapan dan memanggil tool `search_manuals` (RAG).
- Mode Speech = STT → agent yang sama → TTS.
- "LangChain agent" di PRD dibaca sebagai agent rig.
- Mode RAG di UI = agent diwajibkan memakai `search_manuals` dan abstain bila skor di bawah ambang.

## D5. Dataset dikurangi jadi 10 manual
- 10 PDF di `data/manuals/` adalah dataset resmi (PRD menyebut 30). Semua angka "30" di PRD dibaca 10.

## D6. Model di luar image (DIGANTI oleh D15)
- Bobot Whisper (`ggml-base.bin` ~142 MB, atau `ggml-small-q5_1.bin` ~190 MB bila perlu akurasi) dan voice Piper `id_ID-news_tts-medium.onnx` (~63 MB) tidak di-COPY ke image.
- Disimpan di volume `./models:/app/models` (compose.yml) atau diunduh otomatis `entrypoint.sh` saat startup bila belum ada. Target image 150–200 MB.
- Optimasi: `strip = true`, `lto = true`, `codegen-units = 1` di `[profile.release]`; hapus apt cache di tahap runtime.

## D7. Orkestrasi memakai rig saja
- Tidak ada LangChain; agent dan tool lewat rig.

## D8. Desain mengikuti Glissant Design Kit v5
- Menggantikan bagian Design System PRD (Azure Blue, Inter, dst.). Pekerjaan UI lewat agent `glissant-designer`.

## D9. TTS: Piper sebagai proses terpisah, voice Indonesia
- Tetap Piper dengan voice `id_ID-news_tts-medium`, dipanggil dari Rust lewat `tokio::process` (bukan crate, bukan ort/candle).
- Kokoro ditolak: tidak punya suara Indonesia (perlu dicek ulang di model card bila ingin dipertimbangkan lagi).
- Biner Piper masuk image (membawa phonemizer sendiri); ukurannya dicek 16 Des terhadap target 150–200 MB.
- Unduh model saat startup diterima (D6); `/health` melaporkan Speech tidak tersedia sampai model ada.

## D10. Ambang abstain dikalibrasi dari data asli (15 Des)
- `probe` pada 10 manual lampu panggung: skor kemiripan terbaik pertanyaan in-scope 0.52–0.63, out-of-scope (presiden, harga, puisi) 0.37–0.46.
- `MIN_SIMILARITY` default 0.35 → **0.49** (celah sempit, ±0.07; verifikasi ulang dengan golden set 20 pertanyaan).
- Chunk dengan encoding rusak (karakter `æ`, rasio huruf/angka rendah) tidak diindeks; PDF ALPHA WASH 300 (`f54caaaafd593c`) kehilangan sekitar 45% chunk-nya. Pergantian file lebih bersih bila ada.
- `ingest` menghapus dokumen yang filenya sudah tidak ada; `ingest --force` memaksa indeks ulang.

## D11. Ingest: pdftotext utama, pdf-extract sebagai fallback per halaman (15 Des)
- Perbandingan pada 3 PDF (ALPHA BEAM 700, SUPERSHARPY, ALPHA WASH 300): `pdftotext` lebih lengkap (pada SUPERSHARPY `pdf-extract` kehilangan teks: "ambient temperature" 0 dari 2, "safety" 6 dari 13), tetapi menghasilkan karakter `æ` di ALPHA WASH 300 (font encoding rusak) sementara `pdf-extract` bersih di sana. Nomor halaman identik.
- Keputusan: `pdftotext` dulu; halaman yang encodingnya rusak (≥3 karakter `æ`) diganti dari `pdf-extract` bila hasilnya bersih; `pdf-extract` juga jadi upaya terakhir bila poppler gagal. Hasil: ALPHA WASH 300 pulih 40/40 halaman.
- Chunk 800 karakter, overlap 120 (`CHUNK_SIZE`, `CHUNK_OVERLAP`); model `VOYAGE_MODEL` (default `voyage-3.5`), dimensi 1024, retry 429/5xx (backoff 1, 2, 4, 8 dtk, hormati `Retry-After`, maks 5 percobaan).
- Idempoten lewat `content_hash` = sha256(file|halaman|isi), `ON CONFLICT (doc_id, content_hash) DO NOTHING`; hanya chunk baru yang di-embed. Mengubah ukuran chunk memicu indeks ulang otomatis.
- Server otomatis ingest saat start hanya bila tabel `chunks` kosong. Hasil dataset: 10 dokumen, 3651 chunk, 0 dilewati, 189 dtk; ingest ulang 1,2 dtk tanpa embedding baru.
- Ambang abstain 0.49 tetap valid setelah chunk 800/120 (in-scope ≥ 0.522, out-of-scope ≤ 0.451).

## D12. `POST /api/rag` (15 Des)
- Respons JSON (bukan SSE): `answer`, `abstained`, `citations`, `intermediate`. Validasi: kosong → 400, lebih dari 4000 karakter → 413, tanpa panggilan eksternal.
- Retrieval: 20 kandidat vektor (cosine) + 20 full-text (`websearch_to_tsquery('english')`, `ts_rank_cd`), RRF k=60, ambil `RAG_TOP_K`. Kata pertanyaan digabung dengan `or` agar kalimat alami tetap menemukan chunk (AND hampir tidak pernah cocok). Ini full-text Postgres, bukan BM25 (tercatat di README).
- Abstain dua lapis: skor cosine terbaik < `RAG_MIN_SCORE` → pesan abstain tanpa LLM; lalu prompt Claude (konteks = data, `[n]`, pesan abstain persis). Jawaban tanpa satu pun `[n]` yang valid diperlakukan sebagai abstain (tanpa dasar konteks).
- Nama ENV baru `RAG_TOP_K`, `RAG_MIN_SCORE`, `ANTHROPIC_MODEL`; nama lama (`TOP_K`, `MIN_SIMILARITY`, `CHAT_MODEL`) tetap dibaca sebagai cadangan.
- Uji nyata (Claude + Voyage asli): jawaban bersitasi benar untuk 3 pertanyaan in-scope; "presiden pertama" dan prompt injection ditolak. Dengan `RAG_MIN_SCORE=0.35` di `.env`, pertanyaan out-of-scope (skor 0.383) lolos lapis 1 dan baru ditolak lapis 2; nilai terkalibrasi adalah 0.49.

## D13. `POST /api/chat` dan `/api/chat/reset` (15 Des)
- Endpoint chat yang sudah ada dipertahankan (SSE sesuai D2); body cukup `{session_id, message}`, `mode` opsional (default `chat`). `/api/chat/reset` = alias `/api/reset`.
- Tool `search_manuals` memberi nomor `[n]` pada chunk; sitasi = chunk yang ditandai `[n]` di jawaban (fallback: semua passage yang diberikan bila model tidak menomori; kosong saat abstain atau tool tidak dipakai).
- Abstain di chat = kalimat tetap + satu saran pertanyaan; deteksi abstain memakai `starts_with`, jadi saran di belakangnya diperbolehkan.
- Riwayat: 10 pesan terakhir (`HISTORY_MESSAGES`), semua pesan tetap tersimpan. Giliran yang gagal tidak menyimpan apa pun.
- Validasi sama dengan `/api/rag`: terlalu panjang = 413 (sebelumnya 400 di chat).
- Error: 429/overloaded → `rate_limited`, timeout (`LLM_TIMEOUT_SECS`, 60 dtk) → `timeout`, lainnya → `unavailable`; semua `retry: true`, log memuat penyebab dengan kunci disamarkan.
- Catatan: `/api/rag` belum memakai timeout `LLM_TIMEOUT_SECS` (hanya chat dan speech).

## D14. Mode Speech: `POST /api/speech` multipart (15 Des)
- `/api/speech` = multipart (`audio` + `session_id` opsional), respons JSON tunggal (transcript, reply_text, audio_base64, intermediate, timings_ms stt/llm/tts). Jalur SSE lama dipindah ke `/api/speech/stream` (tetap sesuai D2 untuk UI yang menampilkan teks sambil ditulis). Satu pipeline dipakai kedua endpoint.
- WAV hanya PCM 16-bit 16 kHz mono; format lain ditolak (415), bukan dikonversi (image tanpa ffmpeg). Durasi 0 atau < 0,3 s → 400; > 30 s → 413 (sebelumnya 60 s dan resample otomatis).
- Minta ulang tanpa LLM bila transkrip kosong/<2 kata, `no_speech_prob` > `STT_NO_SPEECH_MAX` (0,6) atau rata-rata logprob token < `STT_MIN_AVG_LOGPROB` (-1,0): nilai bawaan whisper.cpp. Ukuran nyata: kalimat Inggris jernih -0,02; kalimat Indonesia -0,15 s.d. -0,36.
- **Suara: dua, bukan satu.** Permintaan menyebut `en_US-lessac-medium`, sedangkan D9 memutuskan suara Indonesia karena pengguna menjawab "tetap Indonesia". Keduanya dipakai: balasan Inggris → lessac, balasan Indonesia → `id_ID-news_tts-medium`. Suara Inggris membaca teks Indonesia tidak dapat dipahami.
- Piper: biner standalone rhasspy/piper 2023.11.14-2 (26,5 MB) masih tersedia; penerusnya OHF-Voice/piper1-gpl hanya merilis wheel Python (~34,8 MB, butuh Python) sehingga lebih besar. Berkas yang tak dipakai (model tashkeel Arab, `piper_phonemize`, pkgconfig) dibuang oleh `scripts/fetch_models.sh`: 52 MB → 41 MB.
- Catatan kinerja: STT 4-17 s untuk ucapan 2-3 s diukur pada build debug (`cargo run`); build release belum diukur.

## D15. Model di-bake ke image, tulis hanya ke /data (15 Des)
- Menggantikan D6 atas permintaan user, agar penilai cukup `docker compose up` tanpa bind mount `./models` dan tanpa unduh saat startup.
- Tahap build `models` menjalankan `scripts/fetch_models.sh --no-piper` (ukuran + SHA-256 diverifikasi); hasilnya `COPY --chown=10001:10001` ke `/app/models`. Binary Piper dari tahap `piper` (pin SHA-256) di `/opt/piper`.
- Satu-satunya tulis saat startup: config voice hasil patch (`*.piper.json`). Dipindah ke `CACHE_DIR` (`/data/cache`); `/data` dibuat di Dockerfile dengan chown 10001 dan dipasang sebagai volume bernama `voxdata` di compose. File WAV sementara TTS memakai `/tmp` (tmpfs).
- Uji: `docker run --read-only --tmpfs /tmp -v voxdata:/data` dengan user bawaan, tanpa mount host.
- Konsekuensi: image lebih besar (model ~280 MB); batas PRD 500 MB tetap jadi acuan.

## D16. Model Whisper dikuantisasi (16 Des)
- Atas permintaan user: `ggml-base-q5_1.bin` (59,7 MB) menggantikan `ggml-base.bin` (148 MB) agar image di bawah 500 MB.
- Piper kini diambil `scripts/fetch_models.sh` di tahap `models` (`/app/models/piper`), tidak lagi tahap `piper` terpisah (merevisi D15).
