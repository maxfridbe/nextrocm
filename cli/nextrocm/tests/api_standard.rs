//! CPU-only source guard for docs/api-standard.md. No device, listener or service is opened.
//! This is a bounded Rust-source recognizer, not a proof of authentication or routing semantics.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const SERVERS: &[&str] = &[
    "home/mod.rs",
    "home/api.rs",
    "image.rs",
    "audio.rs",
    "model3d.rs",
    "serve.rs",
    "switch.rs",
    "video/studio/mod.rs",
    "video/daemon.rs",
];
const TABLES: &[&str] = &[
    "home/routes.rs",
    "home/api/openai.rs",
    "image/routes.rs",
    "audio/routes.rs",
    "model3d/routes.rs",
    "serve/routes.rs",
    "video/studio/routes.rs",
    "video/daemon/routes.rs",
];
const FILE_LINKS: &[&str] = &[
    "/v1/images/files/",
    "/v1/audio/files/",
    "/v1/video/files/",
    "/v1/video/thumbs/",
    "/v1/model3d/files/",
    "/v1/audio/voices/",
];
#[derive(Debug, Clone)]
struct Token {
    text: String,
    string: bool,
    line: usize,
}

// Tokenize comments/strings before looking for routes; multiline attributes remain one token stream.
fn tokens(src: &str) -> Vec<Token> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut line = 1;
    let mut out = Vec::new();
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            if b[i] == b'\n' {
                line += 1;
            }
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i..].starts_with(b"/*") {
            i += 2;
            let mut depth = 1;
            while i < b.len() && depth > 0 {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
            }
            assert_eq!(depth, 0, "unterminated comment");
            continue;
        }
        // Character literals can contain quotes, braces or slash pairs; lifetimes are not literals.
        if b[i] == b'\'' {
            let mut end = i + 1;
            if end < b.len() && b[end] == b'\\' {
                end += 1;
                if end < b.len() && b[end] == b'u' {
                    while end < b.len() && b[end] != b'}' {
                        end += 1;
                    }
                    end += 1;
                } else if end < b.len() && b[end] == b'x' {
                    end += 3;
                } else {
                    end += 1;
                }
            } else if end < b.len() {
                end += src[end..].chars().next().unwrap().len_utf8();
            }
            if end < b.len() && b[end] == b'\'' {
                i = end + 1;
                continue;
            }
        }
        let start = i;
        let at = line;
        // Raw strings (including arbitrary hash delimiters) contain no code tokens.
        let mut q = i;
        if b[q] == b'r' {
            q += 1;
            while q < b.len() && b[q] == b'#' {
                q += 1;
            }
            if q < b.len() && b[q] == b'"' {
                let hashes = q - i - 1;
                let body = q + 1;
                i = body;
                while i < b.len()
                    && !(b[i] == b'"'
                        && i + hashes < b.len()
                        && b[i + 1..i + 1 + hashes].iter().all(|v| *v == b'#'))
                {
                    if b[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
                assert!(i < b.len(), "unterminated raw string");
                out.push(Token {
                    text: src[body..i].into(),
                    string: true,
                    line: at,
                });
                i += 1 + hashes;
                continue;
            }
        }
        if b[i] == b'"' {
            i += 1;
            let body = i;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                if i < b.len() && b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            assert!(i < b.len(), "unterminated string");
            out.push(Token {
                text: src[body..i].into(),
                string: true,
                line: at,
            });
            i += 1;
            continue;
        }
        if b[i].is_ascii_alphanumeric() || b[i] == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
        } else {
            i += 1;
        }
        // Non-ASCII bytes outside strings/comments are kept together at a UTF-8 boundary.
        while !src.is_char_boundary(i) {
            i += 1;
        }
        out.push(Token {
            text: src[start..i].into(),
            string: false,
            line: at,
        });
    }
    out
}
fn is_seq(t: &[Token], words: &[&str]) -> bool {
    t.len() >= words.len() && t.iter().zip(words).all(|(t, w)| !t.string && t.text == *w)
}
fn production(t: Vec<Token>) -> Vec<Token> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if is_seq(&t[i..], &["#", "[", "cfg", "(", "test", ")", "]"]) {
            i += 7;
            while i < t.len() && t[i].text != "{" && t[i].text != ";" {
                i += 1;
            }
            if i < t.len() && t[i].text == ";" {
                i += 1;
                continue;
            }
            let mut depth = 0;
            while i < t.len() {
                if !t[i].string {
                    if t[i].text == "{" {
                        depth += 1;
                    } else if t[i].text == "}" {
                        depth -= 1;
                    }
                }
                i += 1;
                if depth == 0 {
                    break;
                }
            }
        } else {
            out.push(t[i].clone());
            i += 1;
        }
    }
    out
}
#[derive(Debug)]
struct Route {
    method: Option<String>,
    path: String,
    line: usize,
}
fn routes(t: &[Token], manual: bool) -> Vec<Route> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if is_seq(&t[i..], &["#", "[", "route", "("]) {
            let start = i;
            i += 4;
            let mut end = i;
            while end < t.len() && !is_seq(&t[end..], &[")", "]"]) {
                end += 1;
            }
            assert!(end < t.len(), "unclosed route attribute");
            let method = (i..end)
                .find_map(|j| {
                    if ["get", "post", "put", "delete", "patch", "head", "options"]
                        .contains(&t[j].text.as_str())
                        && is_seq(&t[j + 1..], &["="])
                    {
                        Some(t[j].text.to_uppercase())
                    } else {
                        None
                    }
                })
                .expect("route has no recognized HTTP verb");
            let mut count = 0;
            for j in i..end {
                if t[j].string && t[j].text.starts_with('/') {
                    assert!(
                        !t[j].text.contains('\\'),
                        "escaped route requires explicit scanner support"
                    );
                    out.push(Route {
                        method: Some(method.clone()),
                        path: t[j].text.clone(),
                        line: t[start].line,
                    });
                    count += 1;
                }
            }
            assert!(count > 0, "route has no literal path");
            i = end + 2;
            continue;
        }
        if manual && t[i].string && t[i].text.starts_with('/') {
            let prior = &t[i.saturating_sub(8)..i];
            let compared = prior.windows(4).any(|w| {
                is_seq(w, &["path", ".", "starts_with", "("])
                    || is_seq(w, &["path", ".", "strip_prefix", "("])
                    || is_seq(w, &["p", ".", "starts_with", "("])
                    || is_seq(w, &["p", ".", "strip_prefix", "("])
            }) || prior
                .windows(3)
                .any(|w| is_seq(w, &["path", "=", "="]) || is_seq(w, &["p", "=", "="]));
            let tail = &t[i + 1..];
            let bare = is_seq(tail, &["=", ">"]);
            let arm = prior.iter().any(|v| {
                v.string
                    && ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
                        .contains(&v.text.as_str())
            }) && (is_seq(tail, &[")", "=", ">"]) || is_seq(tail, &["|", "("]));
            if compared || bare || arm {
                out.push(Route {
                    method: None,
                    path: t[i].text.clone(),
                    line: t[i].line,
                });
            }
        }
        i += 1;
    }
    out
}
fn allowed(file: &str, r: &Route) -> bool {
    let p = r.path.as_str();
    let method = r.method.as_deref();
    let verb = |want| method.is_none() || method == Some(want);
    // Front-door dispatch prefix only: every leaf is checked in home/api/openai.rs.
    if file == "home/mod.rs" && method.is_none() && p == "/v1/" {
        return true;
    }
    if p.starts_with("/internal_api/") {
        return true;
    }
    if ["/", "/index.html", "/roll"].contains(&p)
        || ["/ui/", "/static/"].iter().any(|x| p.starts_with(x))
    {
        return true;
    }
    if ["/health", "/cert.pem"].contains(&p) {
        return verb("GET");
    }
    let front = file.starts_with("home/");
    if front && p.starts_with("/open/") {
        return true;
    }
    if front && p.starts_with("/rpc/") {
        return verb("POST");
    }
    if front && p == "/openapi.yml" {
        return verb("GET");
    }
    if front && FILE_LINKS.iter().any(|x| p.starts_with(x)) {
        return verb("GET");
    }
    let chat = file == "serve.rs" || file == "serve/routes.rs" || file == "switch.rs";
    if front || chat {
        if p == "/v1/models" {
            return verb("GET");
        }
        if p == "/v1/chat/completions" {
            return verb("POST");
        }
    }
    if front || file == "switch.rs" {
        if ["/v1/images/generations", "/v1/images/edits"].contains(&p) {
            return verb("POST");
        }
    }
    if front {
        if ["/v1/audio/speech", "/v1/audio/transcriptions"].contains(&p) {
            return verb("POST");
        }
        if p == "/v1/realtime" {
            return verb("GET");
        }
    }
    false
}
fn listens(t: &[Token]) -> bool {
    t.windows(4).any(|w| {
        ["TcpListener", "UnixListener"].contains(&w[0].text.as_str())
            && is_seq(&w[1..], &[":", ":", "bind"])
    }) || t.windows(2).any(|w| is_seq(w, &["listen_with", "("]))
}
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read source directory") {
        let path = entry.expect("read source entry").path();
        if path.is_dir() {
            files(&path, out);
        } else if path.extension().is_some_and(|s| s == "rs") {
            out.push(path);
        }
    }
}
#[test]
fn every_route_follows_the_api_standard() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../glue/serve/src");
    for name in SERVERS.iter().chain(TABLES) {
        assert!(
            root.join(name).is_file(),
            "declared server/table missing: {name}"
        );
    }
    let home = tokens(&std::fs::read_to_string(root.join("home/mod.rs")).unwrap());
    assert!(
        home.windows(10).any(|w| is_seq(
            w,
            &[
                "#",
                "[",
                "cfg",
                "(",
                "test",
                ")",
                "]",
                "mod",
                "fixture_tests",
                ";"
            ]
        )),
        "fixture file exclusion requires cfg(test)"
    );
    let mut paths = Vec::new();
    files(&root, &mut paths);
    paths.sort();
    let mut bad = Vec::new();
    let mut count = 0;
    let mut tables = BTreeSet::new();
    for path in paths {
        let name = path.strip_prefix(&root).unwrap().to_str().unwrap();
        // This out-of-line test module is explicitly cfg(test) at its declaration.
        if name == "home/fixture_tests.rs" {
            continue;
        }
        let t = production(tokens(
            &std::fs::read_to_string(&path).expect("read Rust source"),
        ));
        let listening = listens(&t);
        assert!(
            !listening || SERVERS.contains(&name),
            "{name} listens but is absent from SERVERS"
        );
        let rs = routes(&t, SERVERS.contains(&name));
        if !rs.is_empty() && !SERVERS.contains(&name) {
            assert!(
                TABLES.contains(&name),
                "unlisted route declarations: {name}"
            );
            tables.insert(name.to_string());
        }
        for r in rs {
            count += 1;
            if !allowed(name, &r) {
                bad.push(format!("{name}:{}: {:?} {}", r.line, r.method, r.path));
            }
        }
    }
    assert_eq!(
        tables,
        TABLES.iter().map(|s| s.to_string()).collect(),
        "every registered table must be scanned"
    );
    assert!(
        count > 100,
        "only {count} routes found: review scanner coverage"
    );
    assert!(
        bad.is_empty(),
        "routes outside docs/api-standard.md:\n{}",
        bad.join("\n")
    );
}
#[test]
fn scanner_reads_multiline_macros_aliases_and_manual_paths() {
    let t=tokens("#[route(\n post = \"/internal_api/x\",\n alias = \"/old\", tags=\"page\"\n)]\nfn x(){}\nif req.path.starts_with(\"/rpc/\") {}\n(\"GET\",\n\"/health\") => x(),\n\"/other\" => x(),");
    let rs = routes(&t, true);
    assert_eq!(
        rs.iter().map(|r| r.path.as_str()).collect::<Vec<_>>(),
        ["/internal_api/x", "/old", "/rpc/", "/health", "/other"]
    );
    assert_eq!(rs[0].method.as_deref(), Some("POST"));
}
#[test]
fn scanner_ignores_comments_callers_and_test_modules_but_not_later_production() {
    let src = r##"// #[route(get="/fake")]
    /* nested /* #[route(get="/fake")] */ comment */
    call_for(t,"GET","/client",None,5);
    #[cfg(test)] mod tests { #[route(get="/test")] fn x() {} }
    #[route(get=r#"/health"#)] fn real() {}
    "##;
    let rs = routes(&production(tokens(src)), true);
    assert_eq!(rs.len(), 1);
    assert_eq!(rs[0].path, "/health");
}
#[test]
fn classification_rejects_aliases_wrong_verbs_and_public_worker_routes() {
    let check = |file, method: &str, path: &str| {
        allowed(
            file,
            &Route {
                method: Some(method.into()),
                path: path.into(),
                line: 0,
            },
        )
    };
    assert!(check("home/api/openai.rs", "GET", "/v1/audio/files/{name}"));
    assert!(!check(
        "home/api/openai.rs",
        "POST",
        "/v1/audio/files/{name}"
    ));
    assert!(!check("audio/routes.rs", "GET", "/v1/models"));
    assert!(check("serve/routes.rs", "GET", "/v1/models"));
    assert!(check(
        "audio/routes.rs",
        "POST",
        "/internal_api/v1/audio/speech"
    ));
    for p in [
        "/api/status",
        "/openapi.yaml",
        "/openapi.json",
        "/v1/model3d/generate",
        "/rpcish/x",
        "/internal_apiish/x",
    ] {
        assert!(!check("home/routes.rs", "GET", p), "{p}");
    }
}

#[test]
fn unlisted_listeners_and_tables_cannot_pass_inventory() {
    for src in [
        "std::net::TcpListener::bind(addr)",
        "UnixListener::bind(path)",
        "listen_with(addr)",
    ] {
        assert!(listens(&production(tokens(src))));
        assert!(!SERVERS.contains(&"new_server.rs"));
    }
    assert!(!listens(&production(tokens(
        "#[cfg(test)] mod tests { TcpListener::bind(addr); }"
    ))));
    assert!(!listens(&tokens(
        "// TcpListener::bind(addr)\nlet x=\"UnixListener::bind(p)\";"
    )));
    assert_eq!(
        routes(&tokens("#[route(get=\"/health\")] fn x() {}"), false).len(),
        1
    );
    assert!(!TABLES.contains(&"new/routes.rs"));
}
