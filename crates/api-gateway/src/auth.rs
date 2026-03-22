use gittins_engine::UserTier;

pub fn tier_from_bearer(token: Option<&str>) -> UserTier {
    match token {
        Some(t) if t.contains("enterprise") => UserTier::Enterprise,
        Some(t) if t.contains("pro") => UserTier::Pro,
        _ => UserTier::Free,
    }
}
