import pandas as pd
url = "https://github.com/bitext/customer-support-llm-chatbot-training-dataset/raw/main/data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
path_way = r"C:\Users\Udayan\Desktop\udayan\vscode\anacon\FAQcustomer\Data\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
database = pd.read_csv(path_way)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
database["category_encoded"] = le.fit_transform(database["category"])
print(database.columns)
import joblib
joblib.dump(le, "label_encoder.pkl")


##For later
"""le = joblib.load("label_encoder.pkl")
category = le.inverse_transform([predicted_value])
"""

"""nvm i didnt use this"""