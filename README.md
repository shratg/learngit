## 前期准备

### CUDA

1. 在命令行中输入nvidia-smi，查看自己的CUDA Version，并记录自己的GPUid。下载的CUDA版本必须**小于等于**这里显示的版本！（注意**50系**显卡由于架构不同CUDA版本**至少**要是**12.8**）
2. 去官网下载：[Cuda](https://developer.nvidia.com/cuda-downloads)

### Conda（用于管理项目）

1. 下载：直接去官网：[conda](https://www.anaconda.com/installation-success?source=installer)(选择miniConda即可)
2. 安装：运行下载的exe文件，注意在D盘新建一个文件夹（命名随意，以Anaconda为例）用于安装，最好不要默认下载在C盘
3. 配置环境变量：将Anaconda文件夹、Anaconda文件夹下名为Scripts的文件夹以及Anaconda文件夹下名为Library的文件夹下的bin文件夹**共三个**文件夹的路径分别添加到用户变量Path中

> 如果哪里不清楚可以去看这个视频： https://www.bilibili.com/video/BV1ywpgz3EZv/?share_source=copy_web&vd_source=19b3aa5a852c790531d8bc24a2d619b6

### Visual Studio(用于编译C++程序)

1. 注意VS版本与CUDA版本的适配问题。具体可参照该文章寻找合适的版本。[解决Visual Studio与CUDA版本冲突的完整指南-CSDN博客](https://blog.csdn.net/weixin_29233333/article/details/158939100)
2. VS历史版本可在该网站下载：[Visual Studio 2022 发行历史记录 | Microsoft Learn](https://learn.microsoft.com/zh-cn/visualstudio/releases/2022/release-history)

> 安装时务必勾选对应的功能，具体可参照该文章：[【解决】：error:Microsoft Visual C++ 14.0 is required.报错_error: microsoft visual c++ 14.0 or greater is req-CSDN博客](https://blog.csdn.net/weixin_42277380/article/details/126231762?spm=1001.2101.3001.6650.6&utm_medium=distribute.pc_relevant.none-task-blog-2~default~BlogCommendFromBaidu~Rate-6-126231762-blog-125119006.235^v43^pc_blog_bottom_relevance_base5&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2~default~BlogCommendFromBaidu~Rate-6-126231762-blog-125119006.235^v43^pc_blog_bottom_relevance_base5&utm_relevant_index=12)

## 部署

1. 在D盘新建一个文件夹用于保存项目文件

2. 克隆仓库：打开刚才新建的文件夹，并在该路径下打开命令行，输入以下代码，等待下载完成。始终不要关闭命令行。

   ```bash
   git clone https://github.com/IDEA-Research/GroundingDINO.git

3. 下载完成后，输入以下指令：

   ``` 
   cd GroundingDINO

4. 输入以下指令，等待下载完成

   ```
   conda env create -f environment.yaml

5. 下载完成后，**逐条**输入以下指令，等待下载完成：

   ```
   conda init
   conda activate dino  （注意以下所有操作均在该环境下进行，即命令行提示符前应始终显示(dino)）
   mkdir weights
   cd weights
   curl -L -o groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
   
6. 输入以下命令，等待下载完成

   ```
   cd ..
   pip install -e .

## 运行

> 运行前建议先运行以下指令避免一些报错
>
> set CUDA_VISIBLE_DEVICES=你的GPU ID
>
> set HF_ENDPOINT=https://hf-mirror.com    // 这个建议每次运行前都运行一遍，避免链接超时的问题
>
> 
>
> 运行```where nvcc```得到之前CUDA的安装路径
>
> 然后运行代码```set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8```，注意要替换为你个人的CUDA路径
>
> 以我的结果为例：`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe`
>
> 对应 CUDA_HOME：`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`

#### **输入格式**

``` bash
python demo/inference_on_a_image.py \ 不用改
-c groundingdino/config/GroundingDINO_SwinT_OGC.py \ 不用改
-p weights/groundingdino_swint_ogc.pth \ 不用改
-i image_you_want_to_detect.jpg \        用于检测的图片
-o "dir you want to save the output" \   保存结果的文件夹路径
-t "chair"                           \    对于目标物体的描述
--token_spans ""                  \这个参数表示仅选择输入字符串的对应区间作为输入，可以选择不要该参数
[--cpu-only] # open it for cpu mode (如果GPU跑就把这行删掉)
```

#### 可执行的示例：

```bash
python demo/inference_on_a_image.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth -i .asset/cat_dog.jpeg -o logs/1111 -t "There is a cat and a dog in the image ." --token_spans "[[[9, 10], [11, 14]], [[19, 20], [21, 24]]]" --cpu-only

以下输入也是可执行的：
python demo/inference_on_a_image.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth -i .asset/cats.png -o logs/1111 -t "Black cat."
```

> 注1：该项目使用的pytorch版本为2.0.1，与我的5070显卡CUDA版本不兼容。故而我升级到了**2.7.0**版本。如果遇到类似的问题，请去[pytorch官网](https://pytorch.org/get-started/previous-versions/)寻找**与自己CUDA版本对应**的下载指令并在命令行输入。注意：下载前请在requirements.txt文件中将torch和torch vision前面都加上#，避免运行pip install -e .时覆盖版本。
>
> 注2：**pytorch版本过高**（如2.7.0）时，源代码中的一些用法可能已经无法正常使用。我在使用pytorch的2.7.0版本时，通过修改"GroundingDINO\groundingdino\models\GroundingDINO\csrc\MsDeformAttn中的ms_deform_attn_cuda.cu文件"解决了该问题。如果遇到类似问题可以尝试直接复制以下代码替换原本的代码或者告知AI自己的Pytorch版本让其进行修改。
>
> ```
> /*!
> **************************************************************************************************
> * Deformable DETR
> * Copyright (c) 2020 SenseTime. All Rights Reserved.
> * Licensed under the Apache License, Version 2.0 [see LICENSE for details]
> **************************************************************************************************
> * Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
> **************************************************************************************************
> */
> 
> #include <vector>
> #include "ms_deform_im2col_cuda.cuh"
> 
> #include <ATen/ATen.h>
> #include <ATen/cuda/CUDAContext.h>
> #include <cuda.h>
> #include <cuda_runtime.h>
> 
> namespace groundingdino {
> 
> at::Tensor ms_deform_attn_cuda_forward(
>     const at::Tensor &value, 
>     const at::Tensor &spatial_shapes,
>     const at::Tensor &level_start_index,
>     const at::Tensor &sampling_loc,
>     const at::Tensor &attn_weight,
>     const int im2col_step)
> {
>     AT_ASSERTM(value.is_cuda(), "value must be a CUDA tensor");
>     AT_ASSERTM(spatial_shapes.is_cuda(), "spatial_shapes must be a CUDA tensor");
>     AT_ASSERTM(level_start_index.is_cuda(), "level_start_index must be a CUDA tensor");
>     AT_ASSERTM(sampling_loc.is_cuda(), "sampling_loc must be a CUDA tensor");
>     AT_ASSERTM(attn_weight.is_cuda(), "attn_weight must be a CUDA tensor");
> 
>     AT_ASSERTM(value.type().is_cuda(), "value must be a CUDA tensor");
>     AT_ASSERTM(spatial_shapes.type().is_cuda(), "spatial_shapes must be a CUDA tensor");
>     AT_ASSERTM(level_start_index.type().is_cuda(), "level_start_index must be a CUDA tensor");
>     AT_ASSERTM(sampling_loc.type().is_cuda(), "sampling_loc must be a CUDA tensor");
>     AT_ASSERTM(attn_weight.type().is_cuda(), "attn_weight must be a CUDA tensor");
> 
>     const int batch = value.size(0);
>     const int spatial_size = value.size(1);
>     const int num_heads = value.size(2);
>     const int channels = value.size(3);
> 
>     const int num_levels = spatial_shapes.size(0);
> 
>     const int num_query = sampling_loc.size(1);
>     const int num_point = sampling_loc.size(4);
> 
>     const int im2col_step_ = std::min(batch, im2col_step);
> 
>     AT_ASSERTM(batch % im2col_step_ == 0, "batch(%d) must divide im2col_step(%d)", batch, im2col_step_);
> 
>     auto output = at::zeros({batch, num_query, num_heads, channels}, value.options());
> 
>     const int batch_n = im2col_step_;
>     auto output_n = output.view({batch/im2col_step_, batch_n, num_query, num_heads, channels});
>     auto per_value_size = spatial_size * num_heads * channels;
>     auto per_sample_loc_size = num_query * num_heads * num_levels * num_point * 2;
>     auto per_attn_weight_size = num_query * num_heads * num_levels * num_point;
>     for (int n = 0; n < batch/im2col_step_; ++n)
>     {
>         auto columns = output_n.select(0, n);
>         AT_DISPATCH_FLOATING_TYPES(value.scalar_type(), "ms_deform_attn_forward_cuda", ([&] {
>             ms_deformable_im2col_cuda(at::cuda::getCurrentCUDAStream(),
>                 value.data<scalar_t>() + n * im2col_step_ * per_value_size,
>                 spatial_shapes.data<int64_t>(),
>                 level_start_index.data<int64_t>(),
>                 sampling_loc.data<scalar_t>() + n * im2col_step_ * per_sample_loc_size,
>                 attn_weight.data<scalar_t>() + n * im2col_step_ * per_attn_weight_size,
>                 batch_n, spatial_size, num_heads, channels, num_levels, num_query, num_point,
>                 columns.data<scalar_t>());
> 
>         }));
>     }
> 
>     output = output.view({batch, num_query, num_heads*channels});
> 
>     return output;
> }
> 
> 
> std::vector<at::Tensor> ms_deform_attn_cuda_backward(
>     const at::Tensor &value, 
>     const at::Tensor &spatial_shapes,
>     const at::Tensor &level_start_index,
>     const at::Tensor &sampling_loc,
>     const at::Tensor &attn_weight,
>     const at::Tensor &grad_output,
>     const int im2col_step)
> {
> 
>     AT_ASSERTM(value.is_contiguous(), "value tensor has to be contiguous");
>     AT_ASSERTM(spatial_shapes.is_contiguous(), "spatial_shapes tensor has to be contiguous");
>     AT_ASSERTM(level_start_index.is_contiguous(), "level_start_index tensor has to be contiguous");
>     AT_ASSERTM(sampling_loc.is_contiguous(), "sampling_loc tensor has to be contiguous");
>     AT_ASSERTM(attn_weight.is_contiguous(), "attn_weight tensor has to be contiguous");
>     AT_ASSERTM(grad_output.is_contiguous(), "grad_output tensor has to be contiguous");
> 
>     AT_ASSERTM(value.is_cuda(), "value must be a CUDA tensor");
>     AT_ASSERTM(spatial_shapes.is_cuda(), "spatial_shapes must be a CUDA tensor");
>     AT_ASSERTM(level_start_index.is_cuda(), "level_start_index must be a CUDA tensor");
>     AT_ASSERTM(sampling_loc.is_cuda(), "sampling_loc must be a CUDA tensor");
>     AT_ASSERTM(attn_weight.is_cuda(), "attn_weight must be a CUDA tensor");
>     AT_ASSERTM(grad_output.is_cuda(), "grad_output must be a CUDA tensor");
> 
> 
>     const int batch = value.size(0);
>     const int spatial_size = value.size(1);
>     const int num_heads = value.size(2);
>     const int channels = value.size(3);
> 
>     const int num_levels = spatial_shapes.size(0);
> 
>     const int num_query = sampling_loc.size(1);
>     const int num_point = sampling_loc.size(4);
> 
>     const int im2col_step_ = std::min(batch, im2col_step);
> 
>     AT_ASSERTM(batch % im2col_step_ == 0, "batch(%d) must divide im2col_step(%d)", batch, im2col_step_);
> 
>     auto grad_value = at::zeros_like(value);
>     auto grad_sampling_loc = at::zeros_like(sampling_loc);
>     auto grad_attn_weight = at::zeros_like(attn_weight);
> 
>     const int batch_n = im2col_step_;
>     auto per_value_size = spatial_size * num_heads * channels;
>     auto per_sample_loc_size = num_query * num_heads * num_levels * num_point * 2;
>     auto per_attn_weight_size = num_query * num_heads * num_levels * num_point;
>     auto grad_output_n = grad_output.view({batch/im2col_step_, batch_n, num_query, num_heads, channels});
> 
>     for (int n = 0; n < batch/im2col_step_; ++n)
>     {
>         auto grad_output_g = grad_output_n.select(0, n);
>         AT_DISPATCH_FLOATING_TYPES(value.scalar_type(), "ms_deform_attn_backward_cuda", ([&] {
>             ms_deformable_col2im_cuda(at::cuda::getCurrentCUDAStream(),
>                                     grad_output_g.data<scalar_t>(),
>                                     value.data<scalar_t>() + n * im2col_step_ * per_value_size,
>                                     spatial_shapes.data<int64_t>(),
>                                     level_start_index.data<int64_t>(),
>                                     sampling_loc.data<scalar_t>() + n * im2col_step_ * per_sample_loc_size,
>                                     attn_weight.data<scalar_t>() + n * im2col_step_ * per_attn_weight_size,
>                                     batch_n, spatial_size, num_heads, channels, num_levels, num_query, num_point,
>                                     grad_value.data<scalar_t>() +  n * im2col_step_ * per_value_size,
>                                     grad_sampling_loc.data<scalar_t>() + n * im2col_step_ * per_sample_loc_size,
>                                     grad_attn_weight.data<scalar_t>() + n * im2col_step_ * per_attn_weight_size);
> 
>         }));
>     }
> 
>     return {
>         grad_value, grad_sampling_loc, grad_attn_weight
>     };
> }
> 
> } // namespace groundingdino
> ```
>

