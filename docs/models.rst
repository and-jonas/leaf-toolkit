Models
===============

- **Symptoms Detection**
  
  - ``zenkl_et_al_2025b`` *(latest)*
  - ``zenkl_et_al_2025a``
  - ``anderegg_et_al_2025`` *(tracking_latest)*
  - ``anderegg_et_al_2024``

- **Symptoms Segmentation**
  
  - ``zenkl_et_al_2025b`` *(latest)* – uses 1/2 downscaling on the input
  - ``zenkl_et_al_2025a`` – uses full resolution
  - ``anderegg_et_al_2025`` *(tracking_latest)* – uses 1/2 downscaling on the input
  - ``anderegg_et_al_2024`` – uses full resolution

- **Organ Segmentation**
  
  - ``zenkl_et_al_2025b`` *(latest)* – uses 1/4 downscaling on the input

- **Focus Estimation**

  Set ``focus_params.method`` to ``depth`` (the default) for local contrast and
  Depth Anything v2, or ``direct`` for a local TorchScript segmentation model.
  For example:

  .. code-block:: yaml

     focus_params:
       method: direct
       model_name: 'path/to/focus.torchscript'
       patch_sz: [6144, 4096]
       input_scaling: 0.5
       use_gpu: true

  The direct model must accept a batch of RGB tensors normalized with ImageNet
  mean and standard deviation, and return a tensor of shape ``[1, 2, H, W]``
  containing background and in-focus class scores, respectively. Predictions
  are saved at the original resolution with 0 for background and 1 for
  in-focus pixels. Set ``patch_sz`` and ``input_scaling`` to match the model.
  A training ``.ckpt`` must first be exported to TorchScript.

  For the depth method:

  .. note::
     The ``Depth Anything v2`` model is sensitive to input size due to TorchScript export constraints and cannot predict on arbitrary image sizes. Pull requests to fix this are welcome.

  Supported input sizes:
  
  - ``4096x6144`` *(latest)*
  - ``6144x4096``
  - ``4096x4096``
  - ``2048x2048``
  - ``1024x1024``

  Please note that the focus estimation uses 1/4 downscaling on the input.