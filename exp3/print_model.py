import torchvision
def get_model_instance_segmentation():
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=False)

    return model

if __name__ == '__main__':
    print(get_model_instance_segmentation())