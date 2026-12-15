# VoxForte: Rencana Implementasi

Deadline 18 Des 2026. Hari ini 15 Des; jadwal PRD mulai 16 Des (15 Des dipakai untuk setup dan keputusan).
Urutan di bawah mengikuti jadwal PRD. Tiap butir selesai hanya bila `cargo test` hijau.

## 15 Des (hari ini): fondasi, tanpa kode aplikasi
- CLAUDE.md, plan.md, decisions.md; jawab 4 pertanyaan terbuka.
- Cek dataset: `data/manuals/` berisi 10 PDF; dataset resmi dikurangi jadi 10 (D5).
- Siapkan `.env` (di luar repo), akun Voyage, kunci Claude, model whisper `ggml-base.bin` dan voice Piper di `./models` (D6).

## 16 Des: backend RAG, Chat, ingest, Dockerfile awal
1. Skeleton axum: config dari ENV (mode unavailable bila kunci kurang), `/health`, log JSON, rate limit 10 req/menit/IP.
2. Skema Postgres + pgvector (sqlx migration): dokumen, chunk (file, halaman, posisi), embedding, memori percakapan.
3. Ingest: `pdftotext`/ekstraksi PDF → recursive splitter → Voyage voyage-3.5 → upsert idempoten (tanpa duplikat), file rusak/kosong dilewati dengan warning, log jumlah dokumen dan chunk.
4. Retrieval hybrid (vektor + BM25 lewat tsvector), top-k 5, ambang skor untuk abstain.
5. Agent Chat (rig + Claude): system prompt, memori beberapa pesan terakhir, tool `search_manuals`, respons streaming, batas panjang input, deteksi input kosong.
6. Endpoint REST untuk chat dan audio (D2), teks bertahap lewat SSE; payload menyertakan chunk+skor dan respons mentah (bahan panel perantara).
7. Dockerfile awal multi-stage + cargo-chef + HEALTHCHECK; build lokal dan ukur ukuran image.

## 17 Des: Speech, UI, panel perantara, uji 4 jenis input
1. Speech: whisper-rs (STT) dan Piper (TTS); audio ≤ batas durasi; hening/noise → minta ulang, tanpa panggilan LLM.
2. Alur Speech: STT → agent yang sama → TTS, latensi ujung ke ujung < 8 detik, durasi per tahap di log.
3. Frontend React + Vite + shadcn/ui: selector mode, chat dengan panel sumber, kartu dokumen + skor, accordion perantara, tap-to-talk, fallback upload audio.
4. Orb 4 state (idle, listening, thinking, speaking) dengan fallback tanpa WebGL/reduced-motion. VAD dan barge-in ditunda bila waktu mepet.
5. Uji 4 jenis input di tiga mode, plus kasus tambahan PRD (noise, kosong, prompt injection, input 20.000 karakter). Simpan bukti ke `evidence/` mulai hari ini.
6. Golden set 20 pertanyaan untuk hit rate top-k dan abstain.

## 18 Des (pagi): image final, push, uji pull bersih
1. Build image final, cek ukuran < 500 MB dan startup < 30 detik, pastikan tidak ada kunci/.env/audio di image (`docker history`, `docker run ... ls`).
2. Push `forteglissant/voxforte:rc` lalu `:1.0.0` dan `:latest`; repo Public.
3. Hapus image lokal, `docker pull` bersih (idealnya mesin lain/VM bersih), jalankan, cek `/health` dan tiga mode.
4. Kumpulkan bukti, lengkapi README (perintah run, port, ENV), kirim.

## Risiko terbesar
1. **Ukuran image < 500 MB**: whisper-rs (build whisper.cpp), model STT, Piper dan voice bisa menembus batas. Mitigasi: model di luar image (volume atau unduh di entrypoint, D6), strip/lto, ukur sejak 16 Des. Risiko baru: unduh saat startup butuh internet dan bisa melewati batas startup 30 detik.
2. **Perintah `docker run` tunggal vs kebutuhan pgvector**: tanpa Postgres aplikasi tidak jalan. Diputuskan (D1): image app + compose.yml agar penguji bisa menjalankannya tanpa kode sumber.
3. **Waktu**: 12 fitur Must-have dalam ~2,5 hari. Yang paling rawan: orb 3D dan VAD. Fallback: orb sederhana dan push-to-talk.
4. **Penguji tanpa kunci**: aplikasi tidak berfungsi tanpa kunci Claude dan Voyage. README harus jelas, dan uji dari mesin bersih.
5. **Ekosistem Rust**: rig dan whisper-rs lebih kecil; sebagian pipeline ditulis manual. Mitigasi: batasi rig ke pemanggilan agent dan tool.
6. **Latensi** (respons < 3 detik, speech < 8 detik) pada CPU saja, terutama STT lokal.
7. **Dataset**: 10 PDF (D5); PDF hasil pindai tanpa teks akan menghasilkan chunk kosong.

## Status (15 Des malam)
Selesai dan teruji (32 tes hijau, clippy bersih): skeleton axum, `/health`, rate limit, migrasi pgvector, ingest idempoten, hybrid retrieval, gerbang abstain, agent rig + tool `search_manuals` dengan streaming SSE, memori percakapan, Dockerfile awal (277 MB, lolos smoke test).
Belum: uji dengan kunci asli (ingest 10 PDF, kalibrasi `MIN_SIMILARITY`), Speech, UI, README, golden set.
