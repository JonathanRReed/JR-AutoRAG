# Data pipeline runbook

Step 1. Load the batch file for region 1 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Step 2. Load the batch file for region 2 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Step 3. Load the batch file for region 3 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Step 4. Load the batch file for region 4 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

The transform reads each formula with evaluate(expr) after parsing it with eval(compile(expr, 'f', 'eval')).

Step 5. Load the batch file for region 5 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Step 6. Load the batch file for region 6 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Download the manifest from https://data.example.org/manifests?region=6&format=csv before step 7.

Step 7. Load the batch file for region 7 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.

Step 8. Load the batch file for region 8 and check the row count against the manifest. If the counts differ, stop and write the batch id in the incident log before you continue.
