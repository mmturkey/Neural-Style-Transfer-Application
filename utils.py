
import torch
from torchvision import transforms
from PIL import Image
from model_architecture import StyleTransferNet

def load_model(path, device):
    model = StyleTransferNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def stylize_image(model, content_path, style_path, alpha, output_path, device):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    def load_and_preprocess(img_path):
        image = Image.open(img_path).convert("RGB")
        return transform(image).unsqueeze(0).to(device)

    content = load_and_preprocess(content_path)
    style = load_and_preprocess(style_path)
    alpha_tensor = torch.tensor([alpha], dtype=torch.float32).to(device)
    with torch.no_grad():
        output = model(content, style, alpha_tensor).squeeze(0)
    output = output.cpu().clamp(0, 1)
    unnormalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
    )
    output = unnormalize(output)
    output = transforms.ToPILImage()(output.clamp(0, 1))
    output.save(output_path)
