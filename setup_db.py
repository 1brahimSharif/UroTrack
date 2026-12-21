import sqlite3

def init_db():
    # This creates the urotrack_v3.db file in your folder
    conn = sqlite3.connect("urotrack_v3.db")
    cursor = conn.cursor()

    # 1. Create USERS Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL,
            doctor_id INTEGER
        )
    ''')

    # 2. Create LOGS Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            source TEXT NOT NULL,
            risk_score REAL NOT NULL,
            trend_status TEXT,
            data_json TEXT,
            FOREIGN KEY(patient_id) REFERENCES users(id)
        )
    ''')

    # 3. Create the Demo Accounts
    try:
        cursor.execute("INSERT INTO users (username, password, role) VALUES ('dr_ibrahim', 'admin123', 'doctor')")
        doctor_id = cursor.lastrowid
        cursor.execute("INSERT INTO users (username, password, role, doctor_id) VALUES ('patient_john', 'pass123', 'patient', ?)", (doctor_id,))
        conn.commit()
        print("✅ Demo accounts created: 'dr_ibrahim' and 'patient_john'")
    except:
        print("ℹ️ Accounts already exist.")

    conn.close()
    print("✅ urotrack_v3.db successfully created!")

if __name__ == "__main__":
    init_db()