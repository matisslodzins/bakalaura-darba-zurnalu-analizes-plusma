# Samba audita žurnālu analīze

Anomāliju noteikšana Samba failshare audita žurnālos.

## Struktūra

- **v1** — Hibrīdā pieeja 
  - parse_audit_log.py — Samba audit log parsētājs
  - analyse.py — anomāliju detektors

- **v2** — Procesu izraces pieeja 
  - **base** — sākotnējā versija
  - **iter1, iter2, iter3, iter4** — iterācijas
  - parse_audit_log_v2_iter4.py — parsētājs
  - analise_v2_iter4.py — anomāliju detektors 
  - ldap_loader.py — LDAP grupu ielādētājs

## Uzstādīšana

Termināli:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Palaišana

Demo ar parauga datiem:

```bash
python v2/iter4/analise_v2_iter4.py
```

Ar saviem datiem:

```bash
python v2/iter4/parse_audit_log_v2_iter4.py <input_log> <output.csv>
python v2/iter4/analise_v2_iter4.py <output.csv> <output_dir>
```

Kur:
- <input_log> — Samba audit log fails
- <output.csv> — parsētais CSV fails 
- <output_dir> — mape, kur saglabāt rezultātus