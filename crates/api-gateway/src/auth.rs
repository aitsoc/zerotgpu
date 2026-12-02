use std::sync::OnceLock;

use gittins_engine::UserTier;
use jsonwebtoken::{Algorithm, DecodingKey, Validation, decode};
use serde::Deserialize;
use tracing::instrument;

#[derive(Debug, Deserialize, Clone)]
struct AccessClaims {
    exp: Option<u64>,
    tier: Option<String>,
    plan: Option<String>,
    role: Option<String>,
}

#[derive(Debug)]
pub enum AuthError {
    InvalidToken,
}

pub struct GatewayAuth {
    validation: Validation,
    decoding_key: Option<DecodingKey>,
}

impl GatewayAuth {
    fn from_env() -> Self {
        let mut validation = Validation::new(Algorithm::HS256);
        validation.validate_exp = true;
        validation.required_spec_claims.remove("exp");
        let decoding_key = std::env::var("ZEROTGPU_JWT_SECRET")
            .ok()
            .filter(|value| !value.is_empty())
            .map(|secret| {
                DecodingKey::from_secret(secret.as_bytes())
                    .expect("configured JWT secret must not be empty")
            });
        Self {
            validation,
            decoding_key,
        }
    }

    pub fn global() -> &'static Self {
        static AUTH: OnceLock<GatewayAuth> = OnceLock::new();
        AUTH.get_or_init(Self::from_env)
    }

    fn decode_claims(&self, token: &str) -> Option<AccessClaims> {
        let key = self.decoding_key.as_ref()?;
        let claims = decode::<AccessClaims>(token, key, &self.validation)
            .ok()
            .map(|data| data.claims)?;
        let _ = claims.exp;
        Some(claims)
    }

    fn tier_from_claims(claims: &AccessClaims) -> Option<UserTier> {
        claims
            .tier
            .as_deref()
            .or(claims.plan.as_deref())
            .or(claims.role.as_deref())
            .and_then(parse_tier)
    }

    pub fn tier_from_bearer(&self, token: Option<&str>) -> Result<UserTier, AuthError> {
        let Some(token) = token.filter(|value| !value.trim().is_empty()) else {
            return Ok(UserTier::Free);
        };

        if token.split('.').count() == 3 {
            let claims = self.decode_claims(token).ok_or(AuthError::InvalidToken)?;
            return Self::tier_from_claims(&claims).ok_or(AuthError::InvalidToken);
        }

        match token {
            "enterprise-token" => Ok(UserTier::Enterprise),
            "pro-token" => Ok(UserTier::Pro),
            "free-token" => Ok(UserTier::Free),
            _ => Err(AuthError::InvalidToken),
        }
    }
}

fn parse_tier(value: &str) -> Option<UserTier> {
    match value.trim().to_ascii_lowercase().as_str() {
        "enterprise" => Some(UserTier::Enterprise),
        "pro" => Some(UserTier::Pro),
        "free" => Some(UserTier::Free),
        _ => None,
    }
}

#[instrument]
pub fn tier_from_bearer(token: Option<&str>) -> Result<UserTier, AuthError> {
    GatewayAuth::global().tier_from_bearer(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jsonwebtoken::{EncodingKey, Header, encode};

    #[test]
    fn invalid_legacy_token_is_rejected() {
        assert!(matches!(
            tier_from_bearer(Some("definitely-not-a-real-token")),
            Err(AuthError::InvalidToken)
        ));
    }

    #[test]
    fn exact_legacy_enterprise_token_still_works() {
        assert!(matches!(
            tier_from_bearer(Some("enterprise-token")),
            Ok(UserTier::Enterprise)
        ));
    }

    #[test]
    fn jwt_claims_are_validated() {
        let auth = GatewayAuth {
            validation: Validation::new(Algorithm::HS256),
            decoding_key: Some(DecodingKey::from_secret(b"test-secret").unwrap()),
        };
        let token = encode(
            &Header::default(),
            &serde_json::json!({
                "tier": "pro",
                "exp": 4_102_444_800u64
            }),
            &EncodingKey::from_secret(b"test-secret").unwrap(),
        )
        .unwrap();

        assert!(matches!(
            auth.tier_from_bearer(Some(&token)),
            Ok(UserTier::Pro)
        ));
    }
}
