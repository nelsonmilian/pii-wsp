"""Core High-Risk PII schema and label definitions for Nemotron-PII."""

from typing import Dict, List, Set

# 35 Core High-Risk PII / PHI / PCI / Credential entity types mapped from Nemotron-PII
CORE_PII_GROUPS: Dict[str, List[str]] = {
    "names": [
        "first_name",
        "last_name",
    ],
    "emails": [
        "email",
    ],
    "phones": [
        "phone_number",
        "fax_number",
    ],
    "addresses_and_dob": [
        "street_address",
        "postcode",
        "coordinate",
        "date_of_birth",
    ],
    "ids_and_ssns": [
        "ssn",
        "national_id",
        "tax_id",
        "medical_record_number",
        "health_plan_beneficiary_number",
        "certificate_license_number",
        "employee_id",
        "customer_id",
        "license_plate",
        "vehicle_identifier",
        "device_identifier",
        "biometric_identifier",
        "unique_id",
    ],
    "financial": [
        "credit_debit_card",
        "cvv",
        "account_number",
        "bank_routing_number",
        "swift_bic",
    ],
    "credentials_and_ips": [
        "password",
        "pin",
        "api_key",
        "http_cookie",
        "user_name",
        "ipv4",
        "ipv6",
        "mac_address",
    ],
}

CORE_PII_ENTITIES: List[str] = [
    ent for ents in CORE_PII_GROUPS.values() for ent in ents
]
CORE_PII_SET: Set[str] = set(CORE_PII_ENTITIES)

NON_CORE_ENTITIES: Set[str] = {
    "age",
    "blood_type",
    "city",
    "company_name",
    "country",
    "county",
    "date",
    "date_time",
    "education_level",
    "employment_status",
    "gender",
    "language",
    "occupation",
    "political_view",
    "race_ethnicity",
    "religious_belief",
    "sexuality",
    "state",
    "time",
    "url",
}

assert len(CORE_PII_SET) == 35
assert len(CORE_PII_SET & NON_CORE_ENTITIES) == 0
assert len(CORE_PII_SET | NON_CORE_ENTITIES) == 55
