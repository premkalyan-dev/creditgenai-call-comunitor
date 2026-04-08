import psycopg2

print("🔌 Connecting...")

try:
    conn = psycopg2.connect(
        host="db.tzfokjbbrrtzejybiboa.supabase.co",
        database="postgres",
        user="postgres",
        password="AiW29b9a9DeMkjV6",
        port=5432,
        sslmode="require",
        connect_timeout=5
    )

    print("✅ Connected!")

except Exception as e:
    print("❌ Error:", e)