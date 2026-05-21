
from flask import Flask, request, render_template, send_file
from utils import load_model, stylize_image
import os
import torch

app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model('model/style_transfer_model.pth', device)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        content = request.files['content']
        style = request.files['style']
        alpha = float(request.form.get('alpha', 1.0))

        content_path = os.path.join('static', 'content.jpg')
        style_path = os.path.join('static', 'style.jpg')
        output_path = os.path.join('static', 'output.jpg')
        content.save(content_path)
        style.save(style_path)

        stylize_image(model, content_path, style_path, alpha, output_path, device)
        return render_template('index.html', output_image=output_path)
    return render_template('index.html', output_image=None)

if __name__ == '__main__':
    app.run(debug=True)
