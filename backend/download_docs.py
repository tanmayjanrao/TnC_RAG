import pathlib
import requests

OUT = pathlib.Path("data/hsbc")
OUT.mkdir(parents=True, exist_ok=True)

DOCS = {
    # Personal banking / accounts
    "pb_account_terms": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/personal-banking/terms-and-conditions.pdf",
    "account_rules": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/account-rules.pdf",
    "other_tnc": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/other_tnc.pdf",
    "bsbda_tnc": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/BSBDA_tnc.pdf",
    "debit_card_tnc": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/accounts/debit-card/terms-and-conditions.pdf",
    "online_banking_tnc": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/ways-to-bank/online-bank/terms-and-conditions.pdf",
    "push_alert_tnc": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/push_alert_tnc.pdf",
    "welcome_combined_brochure": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/welcome_combined_brochure.pdf",
    "citizens_charter": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/citizens-charter.pdf",
    # Credit cards
    "cc_mitc_premier": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/premier_cc_tariff_mitc.pdf",
    "cc_mitc_t1": "https://hsbc.co.in/content/dam/hsbc/in/documents/help/forms/mitc-t1.pdf",
    "cc_mitc_platinum": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/platinum_mostimp_tnc.pdf",
    "cc_kfs_mitc": "https://www.accountopening.hsbc.co.in/credit-cards18/assets/pdf/kfs_mitc_rocket_statements.pdf",
    "cc_taj_mitc": "https://hsbc.co.in/content/dam/hsbc/in/documents/credit-cards/taj/hsbc-taj-important-terms-and-conditions.pdf",
    "cc_policy": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/hsbc-wpb-policy-inm-credit-cards.pdf",
    "cc_fair_practices_code": "https://forms.hsbc.co.in/content/dam/hsbc/in/documents/credit-cards/fair-practices-code.pdf",
}

headers = {"User-Agent": "Mozilla/5.0"}

for name, url in DOCS.items():
    try:
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()

        if not r.content.startswith(b"%PDF-"):
            print(f"INVALID {name}: Not a valid PDF")
            continue

        (OUT / f"{name}.pdf").write_bytes(r.content)
        print(f"OK     {name} ({len(r.content)//1024} KB)")

    except Exception as e:
        print(f"FAILED {name}: {e}")