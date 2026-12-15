"""Create the login entry for the app.   python make_password_hash.py admin "your password" """
import hashlib, secrets, sys

user = sys.argv[1] if len(sys.argv) > 1 else input("User ID: ")
pw = sys.argv[2] if len(sys.argv) > 2 else input("Password: ")
salt = secrets.token_hex(16)
digest = hashlib.sha256((salt + pw).encode("utf-8")).hexdigest()
print("\nPaste this into Streamlit Cloud -> App settings -> Secrets:\n")
print(f'salt = "{salt}"\n\n[users]\n{user} = "{digest}"')
