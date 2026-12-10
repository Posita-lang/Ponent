//! Stylesheet generation for the HTML renderer and the explain server.
//!
//! # Compact by construction
//!
//! The generators emit minified CSS directly (`:root{--bg:#1e1e2e;…}`), so there
//! is no runtime minify pass and no second cached copy: a "pretty" variant would
//! only add a string to strip.  That was the earlier design — generate indented
//! text, then post-process it — and it existed only because the layout was
//! written for human eyes first; nothing consumes the un-minified form except
//! tests, which assert declarations rather than layout.
//!
//! The served CSS is a **compile-time constant** (`theme_css!` → `concat!`), so
//! there is no runtime build, no `OnceLock` and no minify pass.
//!
//! The palette literals appear **once**: `theme_css!` emits the CSS *and* both
//! [`Stylesheet::dark`] / [`Stylesheet::light`] constructors from the same `$dark`/`$light` values,
//! so one edit per colour.  (They used to be hand-written literals duplicated beside the macro list,
//! pinned by a per-entry `const` assert; generating both sides retired that design.)  Completeness is
//! a type fact, not an assert: a field added to [`Stylesheet`] without a macro entry leaves both
//! generated constructors incomplete (E0063) and fails the build.  The separate `const` block that
//! restated that was deleted — it carried no failure mode the constructors did not.
//!
//! The explain server hashes the exact bytes it serves into
//! `Content-Security-Policy` (`style-src`), which is why the served string must
//! be the same constant everywhere rather than built per call.

/// A set of colour/style values used for rendering diagnostic output.
///
/// Inspired by the `Stylesheet` in `annotate-snippets-rs`.  Each emitter
/// (HTML, terminal, etc.) can use the fields it cares about; unused fields
/// are simply ignored.
#[derive(Debug, Clone, Copy)]
pub struct Stylesheet {
    // ── Foreground / background ──
    pub bg: &'static str,
    pub fg: &'static str,
    pub diag_bg: &'static str,
    pub border: &'static str,

    // ── Diagnostic level accents ──
    pub error_border: &'static str,
    pub error_bg: &'static str,
    pub warning_border: &'static str,
    pub warning_bg: &'static str,
    pub help_border: &'static str,
    pub help_bg: &'static str,

    // ── Semantic colours ──
    pub accent: &'static str,
    pub muted: &'static str,
    pub source_fg: &'static str,
    pub suggestion: &'static str,
    pub help_text: &'static str,
    pub highlight_bg: &'static str,
    pub underline: &'static str,
    pub explain_fg: &'static str,
    pub toggle_bg: &'static str,
}

impl Default for Stylesheet {
    fn default() -> Self {
        Self::dark()
    }
}

/// Generate the served CSS **at compile time** from one literal list.
///
/// Three outputs from one source:
/// * [`DARK_HTML_CSS`] — `:root` plus the `html.light` override (HTML renderer);
/// * [`LIGHT_HTML_CSS`] — `:root` only (a light page has no toggle copy);
/// * both [`Stylesheet`] constructors, generated from the same palette, so
///   palette↔CSS drift is unrepresentable and `Stylesheet` completeness is a
///   compile error (E0063).
///
/// There is no per-entry assert because there is no second copy to assert
/// against: the constructors and both CSS strings are generated from the one
/// literal list.  `concat!` still requires literals, which is why this can be a
/// `&'static str` — no runtime build, no `OnceLock`, no minify pass.
macro_rules! theme_css {
    ($($name:literal => $field:ident => $dark:literal => $light:literal),+ $(,)?) => {
        /// Dark theme with the `.light` override — the HTML renderer's stylesheet.
        ///
        /// `color-scheme` is fixed per block, not `dark light`: the palette is
        /// fixed, so `dark light` only told the UA "either is fine", which painted
        /// light scrollbars/form controls on the dark page (and dark ones on the
        /// `.light` page).  Re-declaring the same value in the override made the
        /// toggle a no-op for native controls as well.
        pub const DARK_HTML_CSS: &str = concat!(
            ":root{color-scheme:dark;", $($name, ":", $dark, ";",)+ "}",
            "html.light{color-scheme:light;", $($name, ":", $light, ";",)+ "}",
        );

        /// Light theme, `:root` only.
        pub const LIGHT_HTML_CSS: &str = concat!(
            ":root{color-scheme:light;", $($name, ":", $light, ";",)+ "}",
        );

        /// Every CSS variable this palette defines, in declaration order.
        pub const THEME_VARS: &[&str] = &[$($name),+];

        /// The `Stylesheet` field generated for each entry of [`THEME_VARS`], same order.
        ///
        /// Exists so the `$name => $field` pairing can be *tested*.  Every other direction is
        /// already guarded (count, distinctness, `root == override_body`, completeness via
        /// E0063), but a swapped field on two palette lines type-checks, keeps the generated CSS
        /// byte-identical (the CSS side uses `$name`/`$dark`), passes every pin in this file —
        /// and silently paints, say, the foreground colour as the background in every non-HTML
        /// emitter.
        pub const THEME_FIELDS: &[&str] = &[$(stringify!($field)),+];

        // The two constructors are **generated from the palette above**, so the
        // palette has exactly one home.  They used to be hand-written literals
        // duplicated against these lines, with a bidirectional const assert as the
        // only thing keeping them equal — 38 literals with a build-time guard instead
        // of a single source.  Model: one edit per colour, and the drift assert below
        // reduces to the *completeness* direction.
        impl Stylesheet {
            /// Dark theme (Catppuccin Mocha) — the default.
            pub const fn dark() -> Self {
                Stylesheet { $($field: $dark,)+ }
            }

            /// Light theme (clean white / Material Design inspired).
            pub const fn light() -> Self {
                Stylesheet { $($field: $light,)+ }
            }
        }

        // No separate completeness `const` block: the two constructors above are the check.  A
        // `Stylesheet` field with no palette line leaves *both* generated initializers incomplete
        // (E0063) and fails the build.  The `let _dark`/`let _light` block that used to sit here
        // restated exactly that with no additional failure mode, so it was deleted rather than kept
        // as a belt identical to the constructor beside it.
    };
}

theme_css!(
    "--bg" => bg => "#1e1e2e" => "#ffffff",
    "--fg" => fg => "#cdd6f4" => "#1e1e2e",
    "--diag-bg" => diag_bg => "#181825" => "#f5f5f5",
    "--border" => border => "#45475a" => "#d0d0d0",
    "--error-border" => error_border => "#f38ba8" => "#d32f2f",
    "--error-bg" => error_bg => "#2a1e1e" => "#fce4e4",
    "--warning-border" => warning_border => "#f9e2af" => "#f57c00",
    "--warning-bg" => warning_bg => "#2a2a1e" => "#fff3e0",
    "--help-border" => help_border => "#94e2d5" => "#00796b",
    "--help-bg" => help_bg => "#1e2a2a" => "#e0f2f1",
    "--accent" => accent => "#89b4fa" => "#1565c0",
    "--muted" => muted => "#6c7086" => "#757575",
    "--source-fg" => source_fg => "#a6adc8" => "#424242",
    "--suggestion" => suggestion => "#a6e3a1" => "#2e7d32",
    "--help-text" => help_text => "#94e2d5" => "#00796b",
    "--highlight-bg" => highlight_bg => "#f38ba833" => "#ffcdd266",
    "--underline" => underline => "#f38ba8" => "#d32f2f",
    "--explain-fg" => explain_fg => "#bac2de" => "#616161",
    "--toggle-bg" => toggle_bg => "#45475a" => "#e0e0e0",
);

// The palette defines exactly 19 CSS variables; `DARK_HTML_CSS`, `LIGHT_HTML_CSS`, `THEME_VARS`,
// and both `Stylesheet` constructors are all generated from it (see `theme_css!` above).  This
// pin is compile-time rather than a `#[cfg(test)]` assert, so a palette edit that changes the
// variable count fails right here on every `cargo check` — the "palette size changed — update the
// pin" contract, enforced in place instead of only when the suite runs unfiltered.
static_assertions::const_assert_eq!(THEME_VARS.len(), 19);

// The count pin covers the size direction; this covers distinctness.  Two
// palette entries with the same `$name` compile (the constructors stay valid,
// the count still passes) and ship duplicate declarations that browsers
// resolve by taking the last one — a silently inconsistent theme.  `str`
// equality is not const, hence the byte loop.
const _: () = {
    const fn bytes_eq(a: &str, b: &str) -> bool {
        let a = a.as_bytes();
        let b = b.as_bytes();
        if a.len() != b.len() {
            return false;
        }
        let mut i = 0;
        while i < a.len() {
            if a[i] != b[i] {
                return false;
            }
            i += 1;
        }
        true
    }
    let mut i = 0;
    while i < THEME_VARS.len() {
        let mut j = i + 1;
        while j < THEME_VARS.len() {
            assert!(
                !bytes_eq(THEME_VARS[i], THEME_VARS[j]),
                "duplicate palette variable name"
            );
            j += 1;
        }
        i += 1;
    }
};

/// The dark-theme stylesheet, as a compile-time constant.
pub fn dark_css() -> &'static str {
    DARK_HTML_CSS
}

/// The light-theme stylesheet (`:root` only), as a compile-time constant.
///
/// No in-tree consumer calls this: the renderers and the explain server serve
/// [`dark_css`], whose `html.light` block carries the light overrides for a page
/// that opts in.  `LIGHT_HTML_CSS` exists for a standalone light-only page
/// (external/static publishing), and `theme_vars`-style completeness tests pin it
/// against the palette so it cannot drift while unused.
pub fn light_css() -> &'static str {
    LIGHT_HTML_CSS
}

/// Every occurrence of `{var}:` in `css`, sliced up to the next `;`.
///
/// The declaration text is what the value pins inspect; `DARK_HTML_CSS` carries each variable twice
/// (`:root` plus the `html.light` override), so this returns every occurrence.  Module-level rather
/// than a nested helper inside `mod tests`: the test-attribute guard flags nested `fn`s that are not
/// `#[test]`s, which would report this one as an orphaned test body.
#[cfg(all(test, not(feature = "shuttle")))]
fn declaration_values<'a>(css: &'a str, var: &str) -> Vec<&'a str> {
    let needle = format!("{var}:");
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(pos) = css[i..].find(&needle) {
        let start = i + pos + needle.len();
        let end = start
            + css[start..]
                .find(';')
                .expect("every declaration must terminate with `;`");
        out.push(&css[start..end]);
        i = end;
    }
    out
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// The completeness half of the palette guarantee.
    ///
    /// `theme_css!` now *builds* both `Stylesheet` literals from the palette, so
    /// a palette line dropped from the invocation is a compile error (missing
    /// field) rather than a silently unstyled CSS variable.  This test closes the
    /// other direction: every declared variable must actually reach both strings
    /// — exactly twice in `DARK_HTML_CSS` (`:root` plus the `html.light`
    /// override) and once in `LIGHT_HTML_CSS`.
    /// A malformed custom-property name (`"--bg color"`) would be dropped by every CSS consumer
    /// while all the other pins still pass: they check that the *declaration text* appears in the
    /// generated stylesheet, not that the name is a legal custom property.  That is the silent-drop
    /// class the completeness assert exists to exclude, one direction of it.
    #[test]
    fn every_theme_var_is_a_valid_css_custom_property_ident() {
        for var in THEME_VARS {
            let Some(rest) = var.strip_prefix("--") else {
                panic!("{var} does not start with `--`");
            };
            assert!(!rest.is_empty(), "{var} has an empty body");
            assert!(!rest.starts_with('-'), "{var} has a third leading dash");
            assert!(
                rest.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
                "{var} contains a byte CSS does not accept in a custom-property ident"
            );
        }
    }

    #[test]
    fn every_theme_var_reaches_both_stylesheets_exactly_once_per_scope() {
        assert!(!THEME_VARS.is_empty());
        // The count pins are substring counts, so a future variable whose name
        // contains another variable's name plus `:` (`--x--bg:` matching `--bg:`)
        // would silently corrupt them.  Cheap pairwise guard — the needles are built
        // once (19, not 19x19 `format!` allocations) because both loops below use
        // them, and the second loop previously rebuilt the same string.
        let needles: Vec<(&str, String)> =
            THEME_VARS.iter().map(|v| (*v, format!("{v}:"))).collect();
        for var in THEME_VARS {
            for (other, _) in &needles {
                // `ends_with` is exactly "a `{other}:` needle could match this declaration's
                // colon": the old `!var.contains(needle)` checked a CSS *name* (never containing
                // `:`) against a needle ending in `:`, so it could not fire.  `ends_with` also
                // permits benign prefixes (`--bgx`), which `contains(other)` would over-reject.
                assert!(
                    *var == *other || !var.ends_with(*other),
                    "{var} ends with `{other}` — its declaration would match the \
                     `{other}:` counting needle; rename one of them"
                );
            }
        }
        for (var, needle) in &needles {
            assert_eq!(
                DARK_HTML_CSS.matches(needle.as_str()).count(),
                2,
                "{var} must appear in `:root` and in `html.light`"
            );
            assert_eq!(
                LIGHT_HTML_CSS.matches(needle.as_str()).count(),
                1,
                "{var} must appear once in the light `:root`"
            );
        }
        // A page opting into `html.light` must get byte-identical declarations to
        // a light-only page, or the two light paths diverge.
        let root = LIGHT_HTML_CSS
            .strip_prefix(":root{")
            .and_then(|rest| rest.strip_suffix('}'))
            .expect("light stylesheet shape changed");
        let override_body = DARK_HTML_CSS
            .split_once("html.light{")
            .and_then(|(_, rest)| rest.strip_suffix('}'))
            .expect("dark stylesheet shape changed");
        assert_eq!(root, override_body);
    }

    /// The **value** direction of the silent-drop class the name pins cover.
    ///
    /// Nothing above looks at values: `--bg => bg => "" => ""` and `--bg => bg => "#fff}" => "#fff}"`
    /// pass every existing pin (names valid, declaration text present twice/once, compact, `;`
    /// count unchanged because the macro supplies its own `;`).  Both ship broken CSS silently — an
    /// empty value is dropped by the browser (unstyled variable), and a `}` closes `:root` early and
    /// strands the remaining declarations outside any rule.  The served bytes are CSP-hashed, so a
    /// broken value ships with a matching hash and no error anywhere; this pin is the only defence.
    #[test]
    fn every_theme_var_has_a_well_formed_value() {
        for var in THEME_VARS {
            for (label, css) in [("dark", DARK_HTML_CSS), ("light", LIGHT_HTML_CSS)] {
                let values = declaration_values(css, var);
                assert!(
                    !values.is_empty(),
                    "{var} is missing from the {label} stylesheet"
                );
                for value in values {
                    assert!(
                        !value.is_empty(),
                        "{var} has an empty value in the {label} stylesheet — CSS drops the \
                         declaration and the variable silently loses its style"
                    );
                    assert!(
                        !value.contains(';') && !value.contains('{') && !value.contains('}'),
                        "{var} value {value:?} in the {label} stylesheet would terminate the \
                         declaration or the rule early"
                    );
                    // A value carrying `:` or a custom-property reference is the other silent
                    // break: `--bg:--accent:#000` ships an invalid declaration, and it *also*
                    // mis-slices `declaration_values`, so every counting pin built on that helper
                    // sees phantom declarations while each name/value pin still passes.
                    assert!(
                        !value.contains(':') && !value.contains("--"),
                        "{var} value {value:?} in the {label} stylesheet contains a colon or a \
                         custom-property reference; it ships as an invalid declaration and breaks \
                         the substring-count pins"
                    );
                    // Every palette value is a hex literal today.  Pinning the format makes a
                    // typo'd digit (`#f38ba8x`, 5 digits) fail here instead of shipping an
                    // unstyled variable behind a valid CSP hash.  A future non-hex colour is a
                    // deliberate, visible edit to this assertion.
                    let hex = value
                        .strip_prefix('#')
                        .filter(|digits| {
                            (digits.len() == 6 || digits.len() == 8)
                                && digits.bytes().all(|b| b.is_ascii_hexdigit())
                        });
                    assert!(
                        hex.is_some(),
                        "{var} value {value:?} in the {label} stylesheet is not `#RRGGBB` or \
                         `#RRGGBBAA`"
                    );
                }
            }
        }
    }

    /// The one association no other pin can see: which `Stylesheet` field each palette line
    /// fills.  Swapping two fields type-checks, keeps every count/distinctness/override pin
    /// green, and leaves the generated CSS byte-identical (it uses `$name`/`$dark`), while
    /// every non-HTML emitter paints the wrong colour.  `THEME_FIELDS` is generated from the
    /// same lines, so this match is the only place the field names are spelled as strings.
    #[test]
    fn theme_field_pairing_matches_the_variable_order() {
        static_assertions::const_assert_eq!(THEME_VARS.len(), THEME_FIELDS.len());
        let dark = Stylesheet::dark();
        let light = Stylesheet::light();
        for (i, var) in THEME_VARS.iter().enumerate() {
            let (dark_val, light_val) = match THEME_FIELDS[i] {
                "bg" => (dark.bg, light.bg),
                "fg" => (dark.fg, light.fg),
                "diag_bg" => (dark.diag_bg, light.diag_bg),
                "border" => (dark.border, light.border),
                "error_border" => (dark.error_border, light.error_border),
                "error_bg" => (dark.error_bg, light.error_bg),
                "warning_border" => (dark.warning_border, light.warning_border),
                "warning_bg" => (dark.warning_bg, light.warning_bg),
                "help_border" => (dark.help_border, light.help_border),
                "help_bg" => (dark.help_bg, light.help_bg),
                "accent" => (dark.accent, light.accent),
                "muted" => (dark.muted, light.muted),
                "source_fg" => (dark.source_fg, light.source_fg),
                "suggestion" => (dark.suggestion, light.suggestion),
                "help_text" => (dark.help_text, light.help_text),
                "highlight_bg" => (dark.highlight_bg, light.highlight_bg),
                "underline" => (dark.underline, light.underline),
                "explain_fg" => (dark.explain_fg, light.explain_fg),
                "toggle_bg" => (dark.toggle_bg, light.toggle_bg),
                other => panic!("unmapped stylesheet field {other:?} for {var}"),
            };
            let css_dark = declaration_values(DARK_HTML_CSS, var);
            let css_light = declaration_values(LIGHT_HTML_CSS, var);
            assert_eq!(
                css_dark[0], dark_val,
                "{var} is paired with the wrong `Stylesheet` field ({})",
                THEME_FIELDS[i]
            );
            assert_eq!(
                css_light[0], light_val,
                "{var} is paired with the wrong light `Stylesheet` field ({})",
                THEME_FIELDS[i]
            );
        }
    }

    /// A copy-paste that put the dark column into the light column would pass every other pin (names
    /// counted, `root == override_body` trivially, compact, counts exact) and reduce the theme toggle
    /// to the visual no-op the `color-scheme` doc describes.  Only "at least one variable differs" is
    /// asserted — `--help-border`/`--help-text` legitimately share a value across both palettes.
    #[test]
    fn the_two_palettes_are_not_identical() {
        let mut any_differs = false;
        for var in THEME_VARS {
            let light = declaration_values(LIGHT_HTML_CSS, var);
            let dark = declaration_values(DARK_HTML_CSS, var);
            assert_eq!(dark.len(), 2, "{var}: expected `:root` plus `html.light`");
            assert_eq!(light.len(), 1, "{var}: expected one light root declaration");
            assert_eq!(
                dark[1], light[0],
                "{var}: the `html.light` override must equal the light root"
            );
            if dark[0] != light[0] {
                any_differs = true;
            }
        }
        assert!(
            any_differs,
            "the dark and light palettes are identical — the theme toggle is a no-op"
        );
    }

    /// The generators emit compact CSS directly: no newlines, no indentation,
    /// no comments.  This is what replaced the runtime `minify_css` pass — if a
    /// pretty-printed block creeps back in, the served bytes silently grow and
    /// the CSP hash changes with them.
    #[test]
    fn generated_css_is_compact_by_construction() {
        let dark = dark_css();
        assert!(!dark.contains('\n'), "no layout to strip: {dark:?}");
        assert!(!dark.contains("/*"), "no comments in served CSS");
        assert!(dark.starts_with(":root{"), "{dark:?}");
        // `color-scheme` is the one declaration that must be present in both
        // blocks; the light override's copy is transitively pinned by
        // `root == override_body`, the dark `:root`'s was not.
        assert!(
            dark.contains(":root{color-scheme:dark;"),
            "dark `:root` must declare `color-scheme:dark` (painted scrollbars): {dark:?}"
        );
        assert!(
            dark.contains("html.light{color-scheme:light;"),
            "the light override must declare `color-scheme:light`: {dark:?}"
        );
        assert!(dark.contains("}html.light{"), "both themes in one string");
        assert!(dark.contains("--error-border:"), "{dark:?}");
        assert!(dark.ends_with('}'), "{dark:?}");

        let light = light_css();
        assert!(light.starts_with(":root{"), "{light:?}");
        assert!(
            !light.contains("html.light"),
            "root-only theme has no toggle copy"
        );
        assert!(light.ends_with('}'), "{light:?}");

        // Compactness is not bought with truncation: every palette declaration
        // survives, in both theme blocks.  An exact count (rather than the old
        // `% 2 == 0`, which any even number satisfied) makes a dropped variable
        // a failure; the `color-scheme` declaration each `:root` carries is the
        // only other `;`.
        assert_eq!(
            dark.matches(';').count(),
            2 * THEME_VARS.len() + 2,
            "declaration count should match the palette exactly"
        );
        assert_eq!(light.matches(';').count(), THEME_VARS.len() + 1);
    }
}
