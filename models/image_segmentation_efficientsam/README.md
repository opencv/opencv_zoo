# image_segmentation_efficientsam

EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything

Notes:
- The current implementation of the EfficientSAM demo uses the EfficientSAM-Ti model, which is specifically tailored for scenarios requiring higher speed and lightweight.
- image_segmentation_efficientsam_ti_2024may.onnx(supports only single point infering)
  - MD5 value: 454fd5443730805d2198c67b63f4ccaa
  - SHA-256 value: da7969c5f1d9a47856acfcfaace5de83ae2746af1cd71a59e948870af73e44c2
- image_segmentation_efficientsam_ti_2025april.onnx
  - MD5 value: 2208ddfcdc1bfd95be95cafbf4c3e0d0
  - SHA-256 value: a78ff5698a8a616f6acc1150808f7da94dda07ba20049c47a479d8fc67e524d7
- image_segmentation_efficientsam_ti_2025april_int8.onnx
  - MD5 value: a1164f44b0495b82e9807c7256e95a50
  - SHA-256 value: 5ecc8d59a2802c32246e68553e1cf8ce74cf74ba707b84f206eb9181ff774b4e


## Demo

### Python
Run the following command to try the demo:

```shell
python demo.py --input /path/to/image
```

**Click** to select foreground points, **drag** to use box to select and **long press** to select background points on the object you wish to segment in the displayed image. After clicking the **Enter**, the segmentation result will be shown in a new window. Clicking the **Backspace** to clear all the prompts.

## Result

Here are some of the sample results that were observed using the model:

![test1_res.jpg](./example_outputs/example1.png)
![test2_res.jpg](./example_outputs/example2.png)

Video inference result:

![sam_present.gif](./example_outputs/sam_present.gif)

## Model metrics:

## License

All files in this directory are licensed under [Apache 2.0 License](./LICENSE).

#### Contributor Details

## Reference

- https://arxiv.org/abs/2312.00863
- https://github.com/yformer/EfficientSAM
- https://github.com/facebookresearch/segment-anything