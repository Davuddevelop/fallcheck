# Reporting a security problem

Please don't open a public issue for it. On GitHub, open the **Security** tab of
this repository and press **Report a vulnerability**.

Worth knowing: fallcheck runs the policy you give it. A `module:function` policy
is ordinary Python, so only run policies and models you trust. A results file
(`runs.jsonl`) from someone else is safe to report on and to compare; replaying it
loads the model and policy files it names on your own disk, and it can never
choose Python code to run. fallcheck makes no
network calls and collects nothing.
