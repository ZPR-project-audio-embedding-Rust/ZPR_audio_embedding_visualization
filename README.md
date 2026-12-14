# Audio Embedding Explorer (ZPR – Temat nr 11)

Interaktywne narzędzie do multimodalnej analizy podobieństwa tekst–audio oraz wizualizacji przestrzeni embeddingów w 2D, napisane w języku Rust i inspirowane projektem [MTG/music-explore](https://github.com/MTG/music-explore).

Aplikacja działa w architekturze klient–serwer: wielowątkowy backend w Ruście zarządza modelem sieci neuronowej, buforem wektorów i redukcją wymiarowości, natomiast lekki frontend webowy w przeglądarce pozwala na żywo eksplorować wykres, wpisywać zapytania tekstowe, wgrywać własne dane oraz odsłuchiwać wybrane utwory.

---

## Główne funkcjonalności

- **Multimodalne wyszukiwanie (tekst - audio):** Obliczanie podobieństwa kosinusowego w czasie rzeczywistym pomiędzy frazą tekstową w języku naturalnym a zbiorem plików audio przy użyciu modelu **LAION-CLAP** (`clap-htsat-unfused` / `larger_clap_music_and_speech`) uruchamianego przez ONNX Runtime.
- **Redukcja wymiarowości 2D:** Interaktywne rzutowanie przestrzeni 512-wymiarowej na płaszczyznę za pomocą algorytmów **UMAP** oraz **t-SNE** z możliwością zmiany metody i parametrów z poziomu interfejsu.
- **Zarządzanie danymi na żywo:** Dodawanie nowych plików dźwiękowych (`.wav`, `.mp3`, `.flac`, `.ogg`), importowanie gotowych, wyliczonych wcześniej embeddingów oraz usuwanie elementów z aktywnej przestrzeni roboczej bez restartu serwera.
- **Interaktywna wizualizacja i odsłuch:** Wykres punktowy oparty na Plotly.js zintegrowany z odtwarzaczem HTML5 `<audio>` odtwarzającym próbkę po kliknięciu w punkt.

---

## Stos technologiczny

- **Backend & API:** Rust, `axum`, `tokio`, `tower-http`, `serde` / `serde_json`, `zip`
- **Wnioskowanie ML:** `ort` (ONNX Runtime), `hf-hub` (automatyczne pobieranie wag z Hugging Face), `tokenizers`, `ndarray`
- **Przetwarzanie audio:** `symphonia`, `rubato`, `realfft`
- **Redukcja wymiarowości:** `manifolds-rs` (UMAP i t-SNE)
- **Frontend:** HTML5, Vanilla JS, Plotly.js

---

## Struktura projektu

Projekt rozdzielony jest na punkt startowy (`main.rs`) oraz modułową bibliotekę (`lib.rs`), co ułatwia równoległą pracę w zespole i testowanie w CI:

```text
ZPR_audio_embedding_visualization/
├── .github/
│   └── workflows/
│       └── ci.yml            # Potok CI (cargo fmt, clippy, test)
├── Cargo.toml                # Zależności i konfiguracja pakietu
├── README.md                 # Dokumentacja projektu
├── static/
│   └── index.html            # Frontend (HTML + JS + Plotly.js + <audio>)
├── src/
│   ├── main.rs               # Start runtime'u Tokio, inicjalizacja stanu i serwera Axum
│   ├── lib.rs                # Główny moduł biblioteczny spinający pozostałe komponenty
│   ├── state.rs              # Współdzielony stan aplikacji (AppState: bufor embeddingów)
│   ├── similarity.rs         # Obliczanie podobieństwa kosinusowego i rankingu
│   ├── projection.rs         # Wrapper na algorytmy redukcji wymiarów (UMAP / t-SNE)
│   ├── embedder.rs           # Interfejs trait EmbeddingModel oraz eksport podmodułów
│   ├── embedder/
│   │   ├── clap.rs           # Obsługa sesji ONNX (LAION-CLAP) i pobierania wag (hf-hub)
│   │   ├── audio.rs          # Dekodowanie audio, resampling i wyliczanie log-mel spektrogramu
│   │   └── text.rs           # Tokenizacja zapytań tekstowych (RoBERTa BPE)
│   ├── api.rs                # Konfiguracja routera Axum i serwowania plików statycznych
│   └── api/
│       ├── routes.rs         # Handlery endpointów REST API
│       └── dto.rs            # Struktury żądań i odpowiedzi JSON (Request / Response)
└── tests/
    └── api_tests.rs          # Testy integracyjne endpointów REST API
```

---

## Przegląd REST API

| Metoda i ścieżka              | Opis                                                                                                                                                                                 |
| :---------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /`                       | Serwuje interfejs webowy (`static/index.html`).                                                                                                                                      |
| `POST /api/audio`             | Przyjmuje pliki audio (`multipart/form-data`), wylicza embeddingi w ONNX, zapisuje w `AppState` i zwraca zaktualizowane współrzędne 2D.                                              |
| `POST /api/embeddings`        | Importuje gotowe wektory embeddingów (pliki `.json` lub archiwum `.zip`) z pominięciem sieci ONNX; każdy import dodaje nowy element (nie podmienia istniejących) i przelicza wykres. |
| `DELETE /api/embeddings/{id}` | Usuwa wybrany utwór lub zewnętrzny embedding z aktywnej przestrzeni.                                                                                                                 |
| `POST /api/search`            | Przyjmuje zapytanie tekstowe (`JSON`), liczy embedding tekstu i zwraca ranking `similarity score` dla wszystkich elementów.                                                          |
| `POST /api/project`           | Przelicza współrzędne 2D dla wybranej metody (`umap` / `tsne`) i parametrów bez ponownego uruchamiania modelu AI.                                                                    |
| `GET /audio/{plik}`           | Strumieniuje wskazany plik dźwiękowy do odtwarzacza `<audio>` w przeglądarce.                                                                                                        |

<!-- TODO: plik audio wskazywać identyfikatorem nadanym przez serwer (np. `GET /api/tracks/{id}/audio`), a nie nazwą pliku. Oryginalna nazwa jest tylko metadaną do wyświetlenia i nigdy nie trafia do ścieżki: chroni to przed ścieżkami typu `../../` oraz przed nazwami zastrzeżonymi na Windows (`con`, `aux`, `nul`). -->

---

## Wymagania i uruchomienie

### Wymagania wstępne

- **Rust instalowany przez [`rustup`](https://rustup.rs).** Wersja kompilatora (1.100.1, razem z `clippy` i `rustfmt`) jest przypięta w pliku `rust-toolchain.toml`, więc cały zespół i CI używają tej samej. Instaluje się ją w kroku 2.
- **Kompilator C/C++ i biblioteki systemowe.** Część zależności (`ort`, `tokenizers`, `hf-hub`) podczas budowania kompiluje kod C/C++ albo pobiera gotowe biblioteki:
  - Linux (Debian/Ubuntu): `sudo apt install build-essential pkg-config libssl-dev`. Na innych dystrybucjach potrzebne są odpowiedniki: kompilator C/C++, `pkg-config` i nagłówki OpenSSL.
  - Windows: Visual Studio Build Tools z pakietem „Desktop development with C++” oraz [Git for Windows](https://gitforwindows.org/).
- **Python 3 z [`pipx`](https://pipx.pypa.io/) albo [`uv`](https://docs.astral.sh/uv/)**: tylko do narzędzi deweloperskich (`pre-commit`, `commitizen`). Sama aplikacja nie wymaga Pythona.
- **Dostęp do internetu** przy pierwszym budowaniu (`ort` pobiera bibliotekę ONNX Runtime) oraz przy **pierwszym uruchomieniu**: program automatycznie pobierze pliki modelu ONNX oraz tokenizer z Hugging Face Hub do lokalnego katalogu cache (`~/.cache/huggingface/`).

### 1. Klonowanie repozytorium

```bash
git clone https://github.com/ZPR-project-audio-embedding-Rust/ZPR_audio_embedding_visualization.git
cd ZPR_audio_embedding_visualization
```

### 2. Narzędzia deweloperskie (jednorazowo, w katalogu repozytorium)

```bash
rustup toolchain install    # Rust z rust-toolchain.toml + clippy + rustfmt
pipx install pre-commit     # albo: uv tool install pre-commit
pipx install commitizen     # albo: uv tool install commitizen
pre-commit install          # instaluje hooki Git opisane w .pre-commit-config.yaml
```

`pre-commit install` trzeba wykonać w każdym nowym klonie repozytorium. Polecenie instaluje trzy hooki:

| Hook         | Uruchamiany przy | Co robi                                                                                                         |
| :----------- | :--------------- | :-------------------------------------------------------------------------------------------------------------- |
| `pre-commit` | `git commit`     | Formatuje kod (`cargo fmt`). Jeśli coś zmienił, commit zostaje przerwany: wystarczy `git add` i ponowny commit. |
| `commit-msg` | `git commit`     | Sprawdza format wiadomości commita (commitizen, zob. [Commity i wersje](#commity-i-wersje-commitizen)).         |
| `pre-push`   | `git push`       | Uruchamia lint i testy jednostkowe (`./scripts/check.sh lint` i `unit`), te same co w CI.                       |

### 3. Uruchomienie serwera

Tryb deweloperski (szybsza kompilacja):

```bash
cargo run
```

Tryb produkcyjny / demonstracyjny:

```bash
cargo run --release
```

Po uruchomieniu należy otworzyć w przeglądarce adres:

```text
http://localhost:3000
```

---

## Testy, lint i CI

Wszystkie kontrole są zebrane w jednym skrypcie, którego używają zarówno hooki, jak i CI. Na Windows skrypt uruchamia się w Git Bash.

```bash
./scripts/check.sh               # wszystko: lint, testy jednostkowe, testy integracyjne
./scripts/check.sh lint          # cargo fmt --check, clippy z -D warnings, cargo doc
./scripts/check.sh unit          # testy jednostkowe i doc-testy
./scripts/check.sh integration   # testy integracyjne z katalogu tests/
cargo test -- --ignored          # testy oznaczone #[ignore] (np. z prawdziwym modelem), tylko ręcznie
```

- Reguły lintów są zapisane w sekcji `[lints]` w `Cargo.toml` oraz w `clippy.toml`.
- Skrypt buduje z flagą `--locked`, więc po każdej zmianie zależności trzeba zacommitować także `Cargo.lock`.
- CI (GitHub Actions, `.github/workflows/ci.yml`) przy każdym pushu uruchamia lint i testy jednostkowe na Linuxie. Przy pull requeście do `main` lub `dev` dochodzą testy integracyjne, a wszystkie kontrole działają także na Windows.

---

## Commity i wersje (commitizen)

Wiadomości commitów piszemy w formacie [Conventional Commits](https://www.conventionalcommits.org/): `typ(zakres): opis`. Format sprawdza [commitizen](https://commitizen-tools.github.io/commitizen/) w hooku `commit-msg`, więc commit z niepoprawną wiadomością zostanie odrzucony. Zamiast pisać wiadomość ręcznie, można użyć polecenia `cz commit`, które kolejno pyta o typ, zakres i opis. Nową wersję wydaje się poleceniem `cz bump`. Na podstawie commitów od ostatniego tagu wybiera ono numer wersji: `fix` podbija numer poprawki, `feat` numer pomniejszy, a dopóki wersja zaczyna się od `0.`, zmiana łamiąca zgodność również podbija tylko numer pomniejszy. Tagi trafiają na GitHub dopiero po `git push --tags`.

---

## Autorzy

- **Wojciech Fiedoruk**
- **Paweł Spirdyowicz**
