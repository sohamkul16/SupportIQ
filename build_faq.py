import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------- IT HELP DESK SUPPORT DATA ----------
faq_data = {
    "question": [

        # 🔥 WIFI ISSUES
        "My office WiFi is not connecting on my laptop",
        "WiFi keeps disconnecting frequently in office",
        "Internet is very slow on company WiFi",
        "Unable to connect to secured office WiFi network",
        "WiFi connected but no internet access",

        # 🔥 VPN ISSUES
        "VPN is not connecting from my home network",
        "VPN connection drops automatically after some time",
        "Unable to access internal tools even after VPN connected",
        "VPN login credentials not working",
        "VPN stuck on connecting state",

        # 🔥 EMAIL ISSUES
        "Not receiving company emails in inbox",
        "Unable to send emails from Outlook",
        "Email attachments are not opening",
        "Mailbox is full and cannot receive emails",
        "Outlook is not syncing properly",

        # 🔥 LAPTOP / SYSTEM
        "My laptop is running very slow suddenly",
        "System is freezing frequently during work",
        "Laptop not turning on properly",
        "Applications are crashing on my system",
        "Blue screen error appearing on startup",

        # 🔥 SOFTWARE ACCESS
        "Unable to login to company portal",
        "Access denied error for internal tools",
        "Forgot my system login password",
        "Software installation blocked by admin",
        "Application not launching after install",

        # 🔥 NETWORK / ACCESS
        "Cannot access shared drive in office network",
        "Printer not connecting to my system",
        "Remote desktop connection not working",
        "Unable to access company intranet",
        "Network drive showing disconnected"
    ],

    "answer": [

        # 🔥 WIFI
        "Please check if WiFi is turned on and you are selecting the correct network. Try disconnecting and reconnecting again. If the issue persists, restart your laptop and router if possible. Also ensure you are within proper range of the network.",

        "Frequent disconnections may be due to weak signal or network congestion. Try moving closer to the router or switching to another network band. Restart your system and forget/reconnect the WiFi network.",

        "Slow internet speed may be caused by heavy usage or network issues. Close unnecessary applications using internet. Try reconnecting to WiFi and check if others are facing the same issue.",

        "Ensure you are entering the correct WiFi password. If authentication fails, forget the network and reconnect again. Contact IT support if your device is not authorized.",

        "This usually indicates network configuration issue. Try restarting your system and reconnecting WiFi. If still no internet, contact IT team to check network connectivity.",

        # 🔥 VPN
        "Check your internet connection first and ensure VPN credentials are correct. Restart VPN client and try again. If issue persists, reinstall VPN software or contact IT support.",

        "VPN disconnection may be due to unstable internet. Ensure strong network connection and avoid switching networks. Try reconnecting and check VPN settings.",

        "Even if VPN is connected, access issues may occur due to permission problems. Try reconnecting VPN and ensure correct profile is selected.",

        "Verify your username and password carefully. If still not working, reset your VPN credentials or contact IT team.",

        "VPN stuck may be due to network restrictions or client issue. Restart system and VPN client. If unresolved, reinstall VPN software.",

        # 🔥 EMAIL
        "Check spam/junk folder and ensure mailbox is not full. Verify internet connection and email sync settings. Restart Outlook and try again.",

        "Ensure internet is working and email settings are correct. Check for any error message in Outlook and restart application.",

        "Attachments may not open due to unsupported format or security restrictions. Download file locally and try again.",

        "Mailbox full error occurs when storage limit is reached. Delete unnecessary emails or archive old messages.",

        "Sync issues may be due to network or server delay. Restart Outlook and check connection status.",

        # 🔥 LAPTOP
        "Slow performance may be due to high CPU usage or low memory. Close unnecessary applications and restart system.",

        "System freezing may be due to hardware or software issue. Restart device and check if issue persists.",

        "Check power supply and battery. Try charging and restarting device. If still not working, contact IT support.",

        "Application crashes may be due to outdated software. Update or reinstall the application.",

        "Blue screen error indicates system crash. Restart system and note error code for troubleshooting.",

        # 🔥 SOFTWARE
        "Ensure correct credentials are used. Reset password if needed and try again.",

        "Access denied usually means permission issue. Contact admin to grant access.",

        "Use password reset option or contact IT support to reset credentials.",

        "Installation blocked due to security policies. Contact admin for approval.",

        "Reinstall application or check system compatibility.",

        # 🔥 NETWORK
        "Ensure you are connected to office network or VPN. Try reconnecting and check access.",

        "Check printer connection and drivers. Restart printer and system.",

        "Ensure remote desktop settings are correct and system is reachable.",

        "Check VPN connection and network access permissions.",

        "Reconnect network drive or map it again using correct path."
    ]
}

# ---------- Convert ----------
df = pd.DataFrame(faq_data)

# ---------- Vectorize ----------
vectorizer = TfidfVectorizer(stop_words="english")
faq_vectors = vectorizer.fit_transform(df["question"])

# ---------- Save ----------
faq_pack = {
    "faq_df": df,
    "vectorizer": vectorizer,
    "faq_vectors": faq_vectors
}

with open("faq_data.pkl", "wb") as f:
    pickle.dump(faq_pack, f)

print(f"✅ Saved {len(df)} IT Helpdesk FAQ entries")