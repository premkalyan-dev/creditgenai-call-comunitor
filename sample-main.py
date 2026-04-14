from dotenv import load_dotenv
import os

load_dotenv()

# Print all env vars that look like connection strings
for key, val in os.environ.items():
    if any(word in key.upper() for word in ['URI', 'URL', 'HOST', 'DSN']):
        print(f"{key} = {val}")