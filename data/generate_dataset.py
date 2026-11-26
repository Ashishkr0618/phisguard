"""Dataset generation script for PhishGuard.

Creates 10,000 balanced samples (5,000 legit, 5,000 phishing) with realistic
domain-level diversity, paths, and email text templates to prevent shortcut learning.
Also generates 50 hand-crafted hard test cases.
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from urllib.parse import urlparse

# Set fixed seed for reproducibility across training runs
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

LEGIT_DOMAINS = [
    "google.com", "microsoft.com", "apple.com", "amazon.com", "github.com",
    "wikipedia.org", "linkedin.com", "nytimes.com", "cnn.com", "stackoverflow.com",
    "spotify.com", "dropbox.com", "slack.com", "zoom.us", "salesforce.com",
    "adobe.com", "atlassian.net", "cloudflare.com", "medium.com", "reddit.com",
    "netflix.com", "paypal.com", "chase.com", "wellsfargo.com", "bankofamerica.com",
    "gitlab.com", "figma.com", "notion.so", "stripe.com", "shopify.com",
    "coursera.org", "mit.edu", "stanford.edu", "harvard.edu", "nih.gov",
    "weather.com", "espn.com", "bbc.com", "reuters.com", "theguardian.com",
]

LEGIT_PATHS = [
    "", "/login", "/account/settings", "/products?id=123", "/blog/post-1",
    "/docs/getting-started", "/user/profile", "/search?q=developer", "/dashboard",
    "/help/articles/1049", "/pricing", "/features", "/about-us", "/contact",
    "/resources/whitepapers", "/events/2026", "/app/home", "/status",
]

LEGIT_EMAIL_TEMPLATES = [
    "Hi team, your weekly progress report is available. You can view the full dashboard here: {url}",
    "Reminder: our project standup is today at 3:00 PM. Access the meeting link: {url}",
    "Thanks for your recent order! Your receipt and shipping details are attached at {url}",
    "The documentation has been updated with the latest API endpoints. Read more at {url}",
    "Your monthly billing statement is now ready to download. View statement: {url}",
    "Security notice: A new sign-in was detected on your account. Review your activity at {url}",
    "Please review and sign the quarterly vendor agreement before Friday: {url}",
    "Here is the slide deck from today's design sprint workshop: {url}",
    "Your weekly digest from engineering is here. Highlights and discussions: {url}",
    "Thanks for subscribing! Manage your preferences or read our latest articles: {url}",
]

PHISH_HOSTS = [
    "192.168.1.104", "45.33.32.156", "185.220.101.5", "104.244.72.115",
    "bit.ly", "tinyurl.com", "rb.gy", "cutt.ly", "is.gd",
    "paypal.com.verify-billing-center.net", "appleid.apple.com.secure-update-acc.org",
    "netflix.account-billing-alert.xyz", "microsoft-login-auth.com",
    "chase.banking-verify-security.top", "wellsfargo-online-secure.cc",
    "secure-banking-portal24.net", "account-suspension-notice.info",
    "identity-verification-team.club", "portal-login-security.live",
    "update-credentials-system.work", "secure-account-validation.xyz",
]

PHISH_PATHS = [
    "/login", "/verify-account", "/secure/signin.php?token=9284",
    "/update-billing-info", "/account/suspended?id=839", "/cgi-bin/login.aspx",
    "/webscr?cmd=_login-run", "/auth/recover?user=victim", "/confirm-identity",
    "/session/restore?redirect=true", "/service/password-reset",
]

PHISH_EMAIL_TEMPLATES = [
    "URGENT: Your account has been temporarily suspended! Verify immediately to prevent termination: {url}",
    "CRITICAL SECURITY ALERT: Unauthorized sign-in attempt detected. Verify your password now: {url}",
    "Action Required: Your billing info is expired. Update within 24 hours or your access is locked: {url}",
    "Your mailbox storage limit has been exceeded. Click immediately to upgrade quota: {url}",
    "Immediate verification required: confirm your online banking credentials to restore access: {url}",
    "Notice of termination: You have 1 unread security message. Login to your secure portal: {url}",
    "Payroll alert: Direct deposit information missing. Update your bank details immediately: {url}",
    "Suspicious transaction of $499.00 flagged. If this was not you, cancel transaction immediately: {url}",
]


def generate_legit_sample(idx: int) -> dict[str, str]:
    """Create a realistic legitimate sample with honest domain and path variance."""
    domain_idx = idx % len(LEGIT_DOMAINS)
    domain = LEGIT_DOMAINS[domain_idx]
    # Expand domain pool to create hundreds of distinct domain groups
    sub_id = idx // len(LEGIT_DOMAINS)
    if sub_id > 0:
        domain = f"corp{sub_id}.{domain}"

    path = random.choice(LEGIT_PATHS)
    protocol = "https" if random.random() > 0.15 else "http"
    url = f"{protocol}://{domain}{path}"
    template = random.choice(LEGIT_EMAIL_TEMPLATES)
    text = template.format(url=url)
    return {"text": text, "url": url, "domain": domain, "label": "0"}


def generate_phish_sample(idx: int) -> dict[str, str]:
    """Create a realistic phishing sample with deceptive hosts and urgent lures."""
    host_idx = idx % len(PHISH_HOSTS)
    host = PHISH_HOSTS[host_idx]
    sub_id = idx // len(PHISH_HOSTS)
    if sub_id > 0 and not host.startswith(("192", "45", "185", "104", "bit", "tiny")):
        host = f"srv{sub_id}.{host}"

    path = random.choice(PHISH_PATHS)
    protocol = "https" if random.random() > 0.5 else "http"
    url = f"{protocol}://{host}{path}"
    template = random.choice(PHISH_EMAIL_TEMPLATES)
    text = template.format(url=url)
    return {"text": text, "url": url, "domain": host, "label": "1"}


def create_dataset(total_per_class: int = 5000) -> list[dict[str, str]]:
    """Assemble 5,000 legitimate and 5,000 phishing samples."""
    samples: list[dict[str, str]] = []
    for i in range(total_per_class):
        samples.append(generate_legit_sample(i))
        samples.append(generate_phish_sample(i))
    random.shuffle(samples)
    return samples


def create_hard_cases() -> list[dict[str, str]]:
    """50 hand-crafted edge cases: tricky legit and calm/sneaky phishing."""
    cases = [
        # Tricky legit: contains login links, urgency, or invoices
        {"text": "URGENT: Server outage reported on cluster 4. On-call engineer please check status: https://status.datadoghq.com", "label": "0", "type": "legit_with_urgency"},
        {"text": "Your Stripe invoice #INV-92819 is due immediately. Review and pay online: https://billing.stripe.com/invoice/92819", "label": "0", "type": "legit_invoice_urgency"},
        {"text": "Please log in to your Atlassian Jira portal to review the Sprint deliverables: https://id.atlassian.com/login", "label": "0", "type": "legit_login_link"},
        {"text": "GitHub password reset confirmation requested. If this was you, visit https://github.com/password_reset", "label": "0", "type": "legit_password_reset"},
        {"text": "Google Workspace security checkup: Review your active sessions at https://myaccount.google.com/security", "label": "0", "type": "legit_security_link"},
        {"text": "Chase Alert: Large withdrawal of $1,200 noticed. View statement: https://www.chase.com/personal/banking", "label": "0", "type": "legit_bank_alert"},
        {"text": "Action required: Renew your domain registration before expiration: https://domains.google.com/renew", "label": "0", "type": "legit_domain_renew"},
        {"text": "Your Zoom meeting starts in 10 minutes. Join here: https://zoom.us/j/9382194819", "label": "0", "type": "legit_meeting_urgency"},
        {"text": "Critical patch available for your Kubernetes deployment: https://kubernetes.io/docs/setup", "label": "0", "type": "legit_critical_patch"},
        {"text": "Wells Fargo notification: Your online banking profile settings have been updated: https://wellsfargo.com", "label": "0", "type": "legit_bank_update"},
        {"text": "Amazon order confirmation: Your package is out for delivery. Track package: https://www.amazon.com/orders", "label": "0", "type": "legit_order_tracking"},
        {"text": "Urgent reminder: Submit your health insurance open enrollment selections: https://workday.company.com/benefits", "label": "0", "type": "legit_benefits_urgent"},
        {"text": "Immediate action required: Complete your mandatory security compliance checklist: https://compliance.corp.com", "label": "0", "type": "legit_compliance_urgent"},
        {"text": "Slack notification: Password changed successfully. If unauthorized, visit https://slack.com/help", "label": "0", "type": "legit_slack_help"},
        {"text": "Microsoft 365: Your account subscription expires in 3 days. Renew at https://admin.microsoft.com/billing", "label": "0", "type": "legit_sub_expire"},
        {"text": "DocuSign: Please review and sign Employee Non-Disclosure Agreement: https://docusign.net/sign/doc-9382", "label": "0", "type": "legit_docusign"},
        {"text": "PayPal: You received $150.00 from Alex. Details at https://www.paypal.com/myaccount/activity", "label": "0", "type": "legit_paypal_payment"},
        {"text": "Apple ID: Receipt for iCloud storage subscription. Manage subscriptions: https://appleid.apple.com/account", "label": "0", "type": "legit_apple_receipt"},
        {"text": "Netflix: We were unable to authorize your payment card. Update card: https://www.netflix.com/youraccount", "label": "0", "type": "legit_payment_declined"},
        {"text": "Dropbox: Shared folder 'Q4 Pitch Deck' was updated by Sarah. View files: https://dropbox.com/s/q4-deck", "label": "0", "type": "legit_dropbox_share"},
        {"text": "LinkedIn: 5 people viewed your profile today. See who viewed: https://linkedin.com/me/analytics", "label": "0", "type": "legit_linkedin_views"},
        {"text": "Figma: Team comments added to Design System v2. View comments: https://www.figma.com/file/ds2", "label": "0", "type": "legit_figma_comments"},
        {"text": "Coursera: Your certificate in Machine Learning is ready! Download at https://coursera.org/verify/ML9284", "label": "0", "type": "legit_certificate"},
        {"text": "Stack Overflow: Someone answered your question on Python regex: https://stackoverflow.com/questions/92819", "label": "0", "type": "legit_stackoverflow"},
        {"text": "Spotify: Your family plan invite was accepted. Manage family members: https://www.spotify.com/account/family", "label": "0", "type": "legit_spotify_family"},

        # Tricky phishing: calm, subtle wording, clean HTTPS, or innocent appearance
        {"text": "Good morning! Attached are the team notes from our sync yesterday. Review them here: https://docs-sharing-portal.xyz/notes", "label": "1", "type": "phish_calm_notes"},
        {"text": "Hey, hope you had a great weekend. Could you take a quick look at this photo gallery? https://bit.ly/summer-party-pics2026", "label": "1", "type": "phish_shortener_casual"},
        {"text": "Welcome to the organization! Please view the company employee onboarding handbook: https://hr-portal-onboarding.top/guide", "label": "1", "type": "phish_hr_handbook"},
        {"text": "Lunch menu for this Friday's catering is posted online: http://192.168.1.104/catering/menu-selection.html", "label": "1", "type": "phish_ip_menu"},
        {"text": "Thanks for catching up yesterday. Let's connect on professional network: https://linkedin.user-connect-hub.cc/profile", "label": "1", "type": "phish_subdomain_brand"},
        {"text": "Here is the revised floor plan for our office relocation: https://workspace-drawings.live/cad-view", "label": "1", "type": "phish_drawings"},
        {"text": "Thank you for attending the community charity webinar. Presentation slides: https://tinyurl.com/webinar-slides-deck", "label": "1", "type": "phish_shortener_webinar"},
        {"text": "Please find the requested customer survey results: https://survey-feedback-collector.work/q3-results", "label": "1", "type": "phish_survey"},
        {"text": "Shared calendar invite: Coffee catchup next Tuesday at 11am: https://calendar-sync-portal.info/invite/938", "label": "1", "type": "phish_calendar"},
        {"text": "Your requested software license certificate is available for download: https://185.220.101.5/licenses/key.zip", "label": "1", "type": "phish_ip_download"},
        {"text": "Hi, check out this interesting research article on AI safety: https://tech-reviews-digest.xyz/article-492", "label": "1", "type": "phish_article"},
        {"text": "Congratulations on your service anniversary! Claim your company gift card: https://rewards-claim-center.club/gift", "label": "1", "type": "phish_gift_card"},
        {"text": "Feedback requested on the draft quarterly budget memo: https://internal-memo-review.online/budget-memo", "label": "1", "type": "phish_internal_memo"},
        {"text": "Your printer scan has been completed. View scanned document: http://45.33.32.156/scan/doc_0492.pdf", "label": "1", "type": "phish_printer_scan"},
        {"text": "New voicemail received (42 seconds). Listen to audio recording: https://voicemail-telecom-services.top/listen", "label": "1", "type": "phish_voicemail"},
        {"text": "Here are the photos from Dave's retirement party: https://cutt.ly/dave-retirement-pics", "label": "1", "type": "phish_shortener_party"},
        {"text": "Shipping address verification for returned item #9284: https://package-redirection-center.net/address", "label": "1", "type": "phish_package_calm"},
        {"text": "Updated vendor payment routing instructions for upcoming invoice: https://accounts-payable-dept.cc/routing", "label": "1", "type": "phish_vendor_routing"},
        {"text": "Conference badge registration confirmation for DevCon 2026: https://devcon-badges-checkin.work/ticket", "label": "1", "type": "phish_conference_badge"},
        {"text": "Quarterly health & wellness subsidy reimbursement form: https://wellness-benefits-claim.info/form", "label": "1", "type": "phish_wellness_form"},
        {"text": "Please confirm the spelling of your name for the project press release: https://press-release-approval.xyz/draft", "label": "1", "type": "phish_press_release"},
        {"text": "Team bowling night RSVP: please mark attendance before Wednesday: https://rb.gy/bowling-rsvp-team", "label": "1", "type": "phish_shortener_rsvp"},
        {"text": "IT department: routine hardware inventory audit: https://it-asset-management-portal.top/checkin", "label": "1", "type": "phish_asset_checkin"},
        {"text": "Here is the recipe you asked for yesterday: http://104.244.72.115/recipes/chocolate-chip-cookies", "label": "1", "type": "phish_ip_recipe"},
        {"text": "Your electronic boarding pass for flight AA492: https://airline-mobile-checkin.live/pass?id=49201", "label": "1", "type": "phish_airline_pass"},
    ]
    return cases


def main():
    """Generate and write dataset.csv and hard_cases.json."""
    data_dir = Path(__file__).resolve().parent
    dataset_path = data_dir / "dataset.csv"
    hard_path = data_dir / "hard_cases.json"

    samples = create_dataset(total_per_class=5000)
    with open(dataset_path, "w", encoding="utf-8") as f:
        f.write("text,url,domain,label\n")
        for s in samples:
            clean_text = s["text"].replace('"', '""')
            f.write(f'"{clean_text}","{s["url"]}","{s["domain"]}",{s["label"]}\n')

    hard_cases = create_hard_cases()
    with open(hard_path, "w", encoding="utf-8") as f:
        json.dump(hard_cases, f, indent=2)

    print(f"Generated {len(samples)} samples to {dataset_path}")
    print(f"Generated {len(hard_cases)} hard cases to {hard_path}")


if __name__ == "__main__":
    main()
