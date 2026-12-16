# Adding team members

On the PC that runs monkeyNG, in the project folder:
```bash
sudo scripts/admin.py add-user person@example.com "Their Name"
```
Press Enter at the password question to get a temporary password. Send the person their login and `Monkey_Analyst_Getting_Started.pdf`, and ask
them to change the password.

## Good to know
- Each knowledge base is private to the person who made it. They can share it with chosen colleagues, but not with everyone at once.
- Administrators can see every report and the documents it uses.
- To block someone: `sudo scripts/admin.py role person@example.com pending`. All commands are in `INSTALL.md`.
