use url_crate::Url;

/// <https://html.spec.whatwg.org/#resolve-a-module-specifier>
pub(crate) fn resolve_a_module_specifier(
    referrer_base_url: &str,
    specifier: &str,
) -> Option<String> {
    // Step 1: Let settingsObject and baseURL be null.
    let base_url = Url::parse(referrer_base_url).ok();
    // Step 2: If referringScript is not null:
    // Note: the caller supplies the referring script's base URL directly; the
    // settings object is only used below for import maps, which are not
    // implemented.
    // Step 2.1: Set settingsObject to referringScript's settings object.
    // Step 2.2: Set baseURL to referringScript's base URL.
    // Step 3: Otherwise:
    // Note: the caller always supplies a referring base URL.
    // Step 3.1: Assert: there is a current settings object.
    // Step 3.2: Set settingsObject to the current settings object.
    // Step 3.3: Set baseURL to settingsObject's API base URL.
    // Step 4: Let importMap be an empty import map.
    // Step 5: If settingsObject's global object implements Window, then set importMap to settingsObject's global object's import map.
    // Note: import maps are not implemented, so the empty import map from step 4 is used.
    // Step 6: Let serializedBaseURL be baseURL, serialized.
    // Step 7: Let asURL be the result of resolving a URL-like module specifier given specifier and baseURL.
    let as_url = base_url.map(|base_url| resolve_a_url_like_module_specifier(specifier, &base_url));
    let as_url = as_url.unwrap_or(None);
    // Step 8: Let normalizedSpecifier be the serialization of asURL, if asURL is non-null; otherwise, specifier.
    // Note: normalizedSpecifier is only consumed by import map lookup, which is not implemented.
    // Step 9: Let result be a URL-or-null, initially null.
    let mut result: Option<Url> = None;
    // Step 10: For each scopePrefix → scopeImports of importMap's scopes:
    // Note: the import map has no scopes.
    // Step 10.1: If scopePrefix is serializedBaseURL, or if scopePrefix ends with U+002F (/) and scopePrefix is a code unit prefix of serializedBaseURL:
    // Step 10.1.1: Let scopeImportsMatch be the result of resolving an imports match given normalizedSpecifier, asURL, and scopeImports.
    // Step 10.1.2: If scopeImportsMatch is not null, then set result to scopeImportsMatch, and break.
    // Step 11: If result is null, set result to the result of resolving an imports match given normalizedSpecifier, asURL, and importMap's imports.
    // Note: the import map has no imports.
    // Step 12: If result is null, set it to asURL.
    if result.is_none() {
        result = as_url;
    }
    // Step 13: If result is not null:
    if let Some(result) = result {
        // Step 13.1: Add module to resolved module set given settingsObject, serializedBaseURL, normalizedSpecifier, and asURL.
        // Note: the resolved module set is not modeled.
        // Step 13.2: Return result.
        return Some(result.as_str().to_owned());
    }
    // Step 14: Throw a TypeError indicating that specifier was a bare specifier, but was not remapped to anything by importMap.
    // Note: the caller turns None into a TypeError.
    None
}

/// <https://html.spec.whatwg.org/#resolve-a-url-like-module-specifier>
fn resolve_a_url_like_module_specifier(specifier: &str, base_url: &Url) -> Option<Url> {
    // Step 1: If specifier starts with "/", "./", or "../":
    if specifier.starts_with('/') || specifier.starts_with("./") || specifier.starts_with("../") {
        // Step 1.1: Let url be the result of URL parsing specifier with baseURL.
        let url = base_url.join(specifier).ok()?;
        // Step 1.2: If url is failure, then return null.
        // Note: `join` failure is the `?` above.
        // Step 1.3: Return url.
        return Some(url);
    }
    // Step 2: Let url be the result of URL parsing specifier (with no base URL).
    let url = Url::parse(specifier).ok();
    // Step 3: If url is failure, then return null.
    let url = url?;
    // Step 4: Return url.
    Some(url)
}
