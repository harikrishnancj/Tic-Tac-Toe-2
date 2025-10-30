import pickle
import numpy as np
import pandas as pd

with open(r'C:\Users\harikrishnan\OneDrive\Desktop\intern\Tic_Tac_Toe 2.1\q_table.pkl', 'rb') as f:
    q_table = pickle.load(f)

print(f"✅ Loaded Q-table with {len(q_table)} states.\n")

rows = []
for state, qs in q_table.items():
    state_str = ''.join(['X' if x == 1 else 'O' if x == -1 else '_' for x in state])
    row = {'State': state_str}
    for i in range(9):
        row[f'Q{i}'] = round(float(qs[i]), 3)
    rows.append(row)

df = pd.DataFrame(rows)
print(df.head(15)) 