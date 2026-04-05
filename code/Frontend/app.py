from flask import Flask, render_template, redirect, request
import mysql.connector
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
import os

app = Flask(__name__)

# MySQL connection setup
mydb = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    port="3306",
    database='DepressionDetection'
)
mycursor = mydb.cursor()

# MySQL query functions
def executionquery(query, values):
    mycursor.execute(query, values)
    mydb.commit()

def retrivequery1(query, values):
    mycursor.execute(query, values)
    return mycursor.fetchall()

def retrivequery2(query):
    mycursor.execute(query)
    return mycursor.fetchall()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get('name')
        email = request.form['email']
        password = request.form['password']
        confirmpassword = request.form['confirmpassword']
        if password == confirmpassword:
            query = "SELECT UPPER(email) FROM users"
            email_data = retrivequery2(query)
            email_data_list = [i[0] for i in email_data]
            if email.upper() not in email_data_list:
                query = "INSERT INTO users (name, email, password) VALUES (%s, %s, %s)"
                values = (name, email, password)
                executionquery(query, values)
                return render_template('index.html', message="Successfully Registered!")
            return render_template('index.html', message="This email ID already exists!")
        return render_template('index.html', message="Confirm password does not match!")
    return render_template('index.html')

@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        
        query = "SELECT UPPER(email) FROM users"
        email_data = retrivequery2(query)
        email_data_list = [i[0] for i in email_data]

        if email.upper() in email_data_list:
            query = "SELECT UPPER(password) FROM users WHERE email = %s"
            values = (email,)
            password_data = retrivequery1(query, values)
            if password.upper() == password_data[0][0]:
                global user_email
                user_email = email
                return redirect("/home")
            return render_template('index.html', message="Invalid Password!")
        return render_template('index.html', message="This email ID does not exist!")
    return render_template('index.html')

# Model Architecture (adjusted to match the saved checkpoint: hidden_dim=256)
class DistilBertBiLSTMClassifier(nn.Module):
    def __init__(self, n_classes, hidden_dim=256, lstm_layers=2, dropout=0.3):
        super(DistilBertBiLSTMClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # LSTM layer (hidden_dim=256 as per the saved model)
        self.lstm = nn.LSTM(
            input_size=768,          # DistilBERT output size
            hidden_size=hidden_dim,   # 256
            num_layers=lstm_layers,   # 2
            batch_first=True,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        # Fully connected layer: input = hidden_dim * 2 (bidirectional) = 512
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, input_ids, attention_mask):
        distilbert_output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = distilbert_output.last_hidden_state
        lstm_out, _ = self.lstm(sequence_output)
        lstm_out_pool, _ = torch.max(lstm_out, dim=1)  # Max pooling
        x = self.dropout(lstm_out_pool)
        logits = self.fc(x)
        return logits

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model path and number of classes
model_path = 'distilbert_bilstm_model.pt'
num_classes = 7

# Load tokenizer and model (with correct hidden_dim=256)
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertBiLSTMClassifier(num_classes, hidden_dim=256)
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model = model.to(device)
model.eval()

def predict_text(text):
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        _, prediction = torch.max(outputs, dim=1)
    
    return prediction.item()

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        input_text = request.form['text_input']
        prediction = predict_text(input_text)

        # Map numeric prediction to mental health class labels
        label_mapping = {
            0: 'Anxiety',
            1: 'Bipolar',
            2: 'Depression',
            3: 'Normal',
            4: 'Personality disorder',
            5: 'Stress',
            6: 'Suicidal'
        }
        predicted_label = label_mapping[prediction]

        return render_template('home.html', input_text=input_text, prediction=predicted_label)

if __name__ == '__main__':
    app.run(debug=True)