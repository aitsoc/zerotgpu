use jsonwebtoken::{Algorithm, DecodingKey, EncodingKey, Header, Validation, decode, encode};
use serde::{Deserialize, Serialize};

const DEVICE_IDENTITY_PURPOSE: &str = "zerotgpu-space-device-api";
const DEVICE_IDENTITY_EXPIRY: u64 = 4_102_444_800;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub space_id: String,
    pub revision: u64,
    pub epoch: u64,
    pub purpose: String,
    pub exp: u64,
}

pub fn issue_device_identity(
    secret: &str,
    space_id: &str,
    revision: u64,
    epoch: u64,
) -> anyhow::Result<String> {
    if secret.len() < 32 || space_id.trim().is_empty() || revision == 0 || epoch == 0 {
        anyhow::bail!("Device API signing secret and placement identity are invalid");
    }
    let claims = DeviceIdentity {
        space_id: space_id.into(),
        revision,
        epoch,
        purpose: DEVICE_IDENTITY_PURPOSE.into(),
        exp: DEVICE_IDENTITY_EXPIRY,
    };
    let key = EncodingKey::from_secret(secret.as_bytes())?;
    Ok(encode(&Header::new(Algorithm::HS256), &claims, &key)?)
}

pub fn verify_device_identity(secret: &str, token: &str) -> anyhow::Result<DeviceIdentity> {
    if secret.len() < 32 || token.trim().is_empty() {
        anyhow::bail!("Device API signing secret or identity token is invalid");
    }
    let mut validation = Validation::new(Algorithm::HS256);
    validation.required_spec_claims.clear();
    validation.validate_exp = true;
    let key = DecodingKey::from_secret(secret.as_bytes())?;
    let claims = decode::<DeviceIdentity>(token, &key, &validation)?.claims;
    if claims.purpose != DEVICE_IDENTITY_PURPOSE
        || claims.space_id.trim().is_empty()
        || claims.revision == 0
        || claims.epoch == 0
    {
        anyhow::bail!("Device API identity claims are invalid");
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &str = "test-device-api-signing-secret-32-bytes-minimum";

    #[test]
    fn signed_identity_is_stable_and_bound_to_placement() {
        let token = issue_device_identity(SECRET, "owner/demo", 3, 9).unwrap();
        assert_eq!(
            verify_device_identity(SECRET, &token).unwrap(),
            DeviceIdentity {
                space_id: "owner/demo".into(),
                revision: 3,
                epoch: 9,
                purpose: DEVICE_IDENTITY_PURPOSE.into(),
                exp: DEVICE_IDENTITY_EXPIRY,
            }
        );
        assert_eq!(
            token,
            issue_device_identity(SECRET, "owner/demo", 3, 9).unwrap()
        );
        assert_ne!(
            token,
            issue_device_identity(SECRET, "owner/demo", 3, 10).unwrap()
        );
        assert!(verify_device_identity("different-device-api-signing-secret", &token).is_err());
    }

    #[test]
    fn identity_issuance_rejects_short_secrets_and_invalid_placement() {
        assert!(issue_device_identity("short", "owner/demo", 1, 1).is_err());
        assert!(issue_device_identity(SECRET, "owner/demo", 0, 1).is_err());
    }
}
