import gradio as gr
from .model_manager import Model_manager
import torch
import random
from PIL import Image
from utils.mask_utils import dilate_mask,erode_mask,feather_mask,overlay_mask
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_manager = Model_manager(device=device)
model_manager.load_all_models()
css = """
#main-tabs [role="tablist"] {
    display: flex !important;
    justify-content: center !important;
    width: 100%;
}

#generated-image-row, #i2i-generated-image-row {
    display: flex !important;
    justify-content: center !important;
}

.source-selection {
    border-top: none !important;
    display: none !important;
}

footer {
    display: none !important;
}
"""
scale_dict = {
    '不修改':0.0,
    '小幅度修改':0.3,
    '中幅度修改':0.5,
    '大幅度修改':0.8,
    '完全修改':1.0
}

def prepare_sam_model(image,request:gr.Request):
    session_id = request.session_hash
    if image is None:
        model_manager.SamModel.clear_session(session_id)
        return None,{'coords':[],'labels':[],'box_points':[]},None
    model_manager.SamModel.set_image(image,session_id)
    return None,{'coords':[],'labels':[],'box_points':[]},None

def collect_controlnet(canny_enabled,canny_scale,canny_file,openpose_enabled,openpose_scale,openpose_file,depth_enabled,depth_scale,depth_file):
    enabled = []
    scales = {}
    files = {}

    configs = [
        ('Canny',canny_enabled,'加入Canny',canny_scale,canny_file),
        ('OpenPose',openpose_enabled,'加入Openpose',openpose_scale,openpose_file),
        ('Depth',depth_enabled,'加入Depth',depth_scale,depth_file)
    ]

    for name, selected, active_label, scale_label, file_path in configs:
        if selected == active_label:
            scale = scale_dict[scale_label]
            if scale == 0.0:
                raise gr.Error(f'{name}已启用，但Scale为0')
            if file_path is None:
                raise gr.Error(f'请上传{name}控制图')

            enabled.append(name)
            scales[name] = scale
            files[name] = file_path

    return enabled, scales, files

def submit_img(mode,prompt,origin_img,negative_prompt=None,enabled=None,scales=None,files=None,ip_adapter_img=None,ip_adapter_img_scale='不修改',mask=None,progress=gr.Progress()):
    def update_generation_progress(pipe, step_index, timestep, callback_kwargs):
        total_steps = len(pipe.scheduler.timesteps)
        current_step = step_index + 1
        progress((step_index + 1, total_steps), desc=f"正在生成图像：{step_index + 1}/{total_steps}")
        return callback_kwargs
    ip_adapter_img_scale = scale_dict[ip_adapter_img_scale]
    if ip_adapter_img_scale > 0.0 and ip_adapter_img is None:
        raise gr.Error('请上传参考图')
    ip_adapter_img = Image.open(ip_adapter_img).convert('RGB') if ip_adapter_img is not None else None
    #调用文生图模型，然后输入prompt，返回一个img
    if mode == 't2i':
        result = model_manager.Text2ImgModel(prompt=prompt,negative_prompt=negative_prompt,height=512,width=512,num_inference_steps=30,guidance_scale=7.5,num_images_per_prompt=1,callback_on_step_end=update_generation_progress).images[0]
    else:
        if origin_img is None:
            raise gr.Error('上传图像')
        if mask is None:
            mask = Image.new('L',origin_img.size,255)
        mask = np.asarray(mask,dtype=np.float32)
        if mask.max() <= 1.0:
            mask = mask * 255
        mask = Image.fromarray(np.clip(mask,0,255).astype(np.uint8))
        controlnet_scale = {}
        controlnet_image = {}
        enabled = enabled if enabled is not None else []
        for name in enabled:
            controlnet_scale[name] = scales[name]
            controlnet_image[name] = Image.open(files[name]).convert('RGB')
        result = model_manager.Img2ImgModel.generate(image=origin_img,mask=mask.convert('L'),prompt=prompt,negative_prompt=negative_prompt,num_inference_steps=30,guidance_scale=7.5,control_image=controlnet_image,controlnet_conditioning_scale=controlnet_scale,refer_image=ip_adapter_img,ip_adapter_scale=ip_adapter_img_scale,callback_on_step_end=update_generation_progress)
    return gr.update(value=result,visible=True)

# def change_Tabs(value):
#     if value == '文字生成图像':
#         return gr.update(selected='text')
#     else:
#         return gr.update(selected='edit')

def select_point_mask(origin_img,select_type,point_type,point_state,evt:gr.SelectData,request:gr.Request):
    session_id = request.session_hash
    if not model_manager.SamModel.has_image(session_id):
        raise gr.Error('请先上传原图')
    x,y = evt.index
    if select_type == '点选模式':
        coords = point_state['coords'] + [[x,y]]
        labels = point_state['labels'] + [1 if point_type == '修改点' else 0]
        best_mask,_ = model_manager.SamModel.predict(coords,labels,session_id=session_id)

        mask_preview = overlay_mask(origin_img, best_mask)
        return mask_preview,{'coords':coords,'labels':labels,'box_points':point_state['box_points']},best_mask
    else:
        box_points = point_state.get('box_points',[])
        if len(box_points) == 0:
            box_points = [[x,y]]
            return None,{'coords':point_state['coords'],'labels':point_state['labels'],'box_points':box_points},None
        
        else:
            x1,y1 = box_points[-1]
            if x1 == x or y1 == y:
                raise gr.Error('你要画一个矩形，不能是一条线')
            box = [min(x1,x),min(y1,y),max(x1,x),max(y1,y)]

        best_mask,_ = model_manager.SamModel.predict(box=box,session_id=session_id)

        mask_preview = overlay_mask(origin_img, best_mask)
        return mask_preview,{'coords':point_state['coords'],'labels':point_state['labels'],'box_points':[]},best_mask

def plus_mask(mask,origin_img):
    if mask is None:
        raise gr.Error('请先有一个初步的修改区域')
    mask = dilate_mask(mask)
    mask_preview = overlay_mask(origin_img,mask)
    return mask_preview,mask

def minor_mask(mask,origin_img):
    if mask is None:
        raise gr.Error('请先有一个初步的修改区域')
    mask = erode_mask(mask)
    mask_preview = overlay_mask(origin_img,mask)
    return mask_preview,mask

def fea_mask(mask,origin_img):
    if mask is None:
        raise gr.Error('请先有一个初步的修改区域')
    mask = feather_mask(mask)
    mask_preview = overlay_mask(origin_img,mask)
    return mask_preview,mask

def clear_img(request:gr.Request):
    session_id = request.session_hash
    model_manager.SamModel.clear_session(session_id)
    return None,{'coords':[],'labels':[],'box_points':[]},None

def continue_edit(image,request:gr.Request):
    if image is None:
        raise gr.Error('请先生成图像')
    
    return image,None,{'coords':[],'labels':[],'box_points':[]},None,gr.update(selected='edit')

def unload_session(request:gr.Request):
    model_manager.SamModel.clear_session(request.session_hash) 

with gr.Blocks(css = css) as demo:
    # with gr.Row():
    gr.HTML("<h2 style='text-align:center;'>请选择您的生成图像模式：</h2>")
    # with gr.Row():
    #     mode = gr.Radio(choices=['文字生成图像','已有图像生成图像'],label='生成图像模式',value = '文字生成图像', interactive = True,elem_id='mode-radio')
    with gr.Tabs(selected='text',elem_id = 'main-tabs') as tabs:
        #文生图
        with gr.Tab('文字生成图像',visible=True,id='text'):
            with gr.Row():
                with gr.Column(scale=2):
                    text_prompt = gr.Textbox(label='正向提示词',placeholder='请详细描述您想生成的图像',lines=5)
                    text_negative_prompt = gr.Textbox(label='负向提示词（可选）',placeholder='请输入您不希望生成的内容',lines=3)
                    submit_btn = gr.Button(value='生成图像',variant='primary')
                    loading_bar = gr.Textbox(label='生成进度',interactive=False)

                with gr.Column(scale=3):
                    with gr.Row(elem_id="generated-image-row"):
                        img = gr.Image(visible=True,height=512,width=512,min_width=512,scale=0,type='pil',show_label=False,container=False)
                    editimg_btn = gr.Button(value='继续编辑')
        #已有图像生成图像
        # 已有图像生成图像
        with gr.Tab('已有图像生成图像',id='edit',render_children=True):
            with gr.Row():
                # 左侧：生成参数
                with gr.Column(scale=1,min_width=300):
                    text_prompt_i2i = gr.Textbox(label='正向提示词',placeholder='请描述您想修改的内容',lines=5)
                    text_negative_prompt_i2i = gr.Textbox(label='负向提示词（可选）',placeholder='请输入您不希望生成的内容',lines=3)

                    with gr.Accordion('Canny 边缘控制',open=False):
                        with gr.Row():
                            canny_img = gr.Radio(choices=['加入Canny','不加Canny'],value='不加Canny',label='是否启用')
                            canny_img_scale = gr.Dropdown(choices=['不修改','小幅度修改','中幅度修改','大幅度修改','完全修改'],value='不修改',label='修改程度')
                        canny_img_file = gr.File(label='上传Canny控制图',file_types=['image'],type='filepath')

                    with gr.Accordion('OpenPose 姿态控制',open=False):
                        with gr.Row():
                            openpose_img = gr.Radio(choices=['加入Openpose','不加Openpose'],value='不加Openpose',label='是否启用')
                            openpose_img_scale = gr.Dropdown(choices=['不修改','小幅度修改','中幅度修改','大幅度修改','完全修改'],value='不修改',label='修改程度')
                        openpose_img_file = gr.File(label='上传OpenPose控制图',file_types=['image'],type='filepath')

                    with gr.Accordion('Depth 深度控制',open=False):
                        with gr.Row():
                            depth_img = gr.Radio(choices=['加入Depth','不加Depth'],value='不加Depth',label='是否启用')
                            depth_img_scale = gr.Dropdown(choices=['不修改','小幅度修改','中幅度修改','大幅度修改','完全修改'],value='不修改',label='修改程度')
                        depth_img_file = gr.File(label='上传Depth控制图',file_types=['image'],type='filepath')

                    with gr.Accordion('IP-Adapter 图像引导',open=False):
                        ip_adapter_img = gr.File(label='上传参考图像',file_types=['image'],type='filepath')
                        ip_adapter_img_upload_info = gr.Textbox(interactive=False,value='',visible=False)
                        ip_adapter_img_scale = gr.Dropdown(choices=['不修改','小幅度修改','中幅度修改','大幅度修改','完全修改'],value='不修改',label='修改程度')

                    submit_btn_i2i = gr.Button(value='生成图像',variant='primary')
                    loading_bar_i2i = gr.Textbox(label='生成进度',interactive=False)

                # 右侧：图像编辑工作区
                with gr.Column(scale=3):
                    with gr.Row():
                        # 第一列：原始图像与区域选择
                        with gr.Column(scale=1,min_width=280):
                            gr.Markdown('### 原始图像')
                            origin_img = gr.Image(type='pil',interactive=True,sources=['upload'],height=350,min_width=280,scale=1,show_label=False,container=True)

                            select_type = gr.Radio(choices=['点选模式','框选模式'],value='点选模式',label='区域选择模式')
                            point_type = gr.Radio(choices=['修改点','不动点'],value='修改点',label='点的类型')

                        # 第二列：修改区域预览与操作按钮
                        with gr.Column(scale=1,min_width=280):
                            gr.Markdown('### 修改区域预览')
                            mask_img = gr.Image(type='pil',height=350,min_width=280,scale=1,show_label=False,container=True)

                            with gr.Row():
                                plus_btn = gr.Button('扩大区域')
                                minor_btn = gr.Button('缩小区域')

                            with gr.Row():
                                feather_btn = gr.Button('边缘羽化')
                                clear_btn = gr.Button('清空选区')

                        # 第三列：生成结果
                        with gr.Column(scale=1,min_width=280):
                            gr.Markdown('### 生成结果')
                            i2i_img = gr.Image(visible=True,height=350,min_width=280,scale=1,type='pil',show_label=False,container=True)

                            editimg_btn_i2i = gr.Button(value='继续编辑')

            point_state = gr.State(value={'coords':[],'labels':[],'box_points':[]})
            mask_state = gr.State(value=None)

    files_state = gr.State(value={})
    scales_state = gr.State(value={})
    enabled_state = gr.State(value=[])
    
    text1 = gr.State(value='t2i')
    text2 = gr.State(value='i2i')
    empty_img = gr.State(value = None)
    submit_btn.click(fn=submit_img,inputs=[text1,text_prompt,empty_img,text_negative_prompt],outputs=img,concurrency_id='diffusion',concurrency_limit=1,show_progress='full',show_progress_on=loading_bar)

    submit_btn_i2i.click(fn=collect_controlnet,
    inputs=[canny_img,canny_img_scale,canny_img_file,openpose_img,openpose_img_scale,openpose_img_file,depth_img,depth_img_scale,depth_img_file],
    outputs=[enabled_state,scales_state,files_state]).success(
        fn=submit_img,
        inputs=[text2,text_prompt_i2i,origin_img,text_negative_prompt_i2i,enabled_state,scales_state,files_state,ip_adapter_img,ip_adapter_img_scale,mask_state],
        outputs=i2i_img,concurrency_id='diffusion',concurrency_limit=1,show_progress='full',show_progress_on=loading_bar_i2i)    
    origin_img.upload(fn=prepare_sam_model,inputs=origin_img,outputs=[mask_img,point_state,mask_state],concurrency_id='sam',concurrency_limit=1)
    
    origin_img.select(fn=select_point_mask,inputs=[origin_img,select_type,point_type,point_state],outputs = [mask_img,point_state,mask_state],concurrency_id='sam',concurrency_limit=1)
    
    origin_img.clear(fn = clear_img,outputs=[mask_img,point_state,mask_state],concurrency_id='sam',concurrency_limit=1)

    clear_btn.click(fn=lambda:(None,{'coords':[],'labels':[],'box_points':[]},None),inputs = None,outputs=[mask_img,point_state,mask_state])
    
    editimg_btn.click(fn=continue_edit,inputs=img,outputs=[origin_img,mask_img,point_state,mask_state,tabs]).then(fn=prepare_sam_model,inputs=origin_img,outputs=[mask_img,point_state,mask_state],concurrency_id='sam',concurrency_limit=1,show_progress='minimal')

    editimg_btn_i2i.click(fn=continue_edit,inputs=i2i_img,outputs=[origin_img,mask_img,point_state,mask_state,tabs]).then(fn=prepare_sam_model,inputs=origin_img,outputs=[mask_img,point_state,mask_state],concurrency_id='sam',concurrency_limit=1,show_progress='minimal')

    # mode.change(fn=change_Tabs,inputs=mode,outputs=tabs)

    plus_btn.click(fn = plus_mask,inputs = [mask_state,origin_img],outputs = [mask_img,mask_state])
    minor_btn.click(fn = minor_mask,inputs = [mask_state,origin_img],outputs = [mask_img,mask_state])
    feather_btn.click(fn = fea_mask,inputs = [mask_state,origin_img],outputs = [mask_img,mask_state])
    select_type.change(fn=lambda:(None,{'coords':[],'labels':[],'box_points':[]},None),outputs=[mask_img,point_state,mask_state])
demo.unload(fn=unload_session)

if __name__ == '__main__':
    demo.queue().launch()
