# Deploy su Railway (mobile_app)

## Prerequisiti
- Repository su GitHub con questi file aggiornati.
- Account Railway.

## Passi
1. Vai su Railway e crea `New Project`.
2. Scegli `Deploy from GitHub repo`.
3. Seleziona il repository.
4. Railway rilevera Python e installera `requirements.txt`.
5. Verifica che usi il `Procfile`:
   - `web: gunicorn mobile_app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
6. Avvia il deploy.
7. Apri il dominio pubblico assegnato da Railway.

## Uso
- Home: `/`
- Nuovo job: form nella home
- Stato job: pagina `/job/<job_id>` (aggiornamento automatico)

## Note importanti
- I job live girano in memoria del processo web.
- Se Railway riavvia il servizio, i job in corso si interrompono.
- Per carichi piu alti o affidabilita maggiore, usare un worker separato e storage persistente.
