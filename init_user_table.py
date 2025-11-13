import sqlite3

conn = sqlite3.connect("health_history.db")
c = conn.cursor()

# Create users table
c.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT
)
""")

# Add username column to checks if missing
c.execute("PRAGMA table_info(checks)")
columns = [col[1] for col in c.fetchall()]
if "username" not in columns:
    c.execute("ALTER TABLE checks ADD COLUMN username TEXT")

conn.commit()
conn.close()
print("✅ Users table added and checks table updated.")
