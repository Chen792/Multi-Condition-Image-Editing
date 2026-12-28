# import gradio as gr


# def return_format_name(name,age):

#     return f'your name is {name}, and you are {age} years old.' 


# with gr.Blocks() as demo:
#     with gr.Row():
#         with gr.Column(scale = 5):
#             name_textbox = gr.Textbox(label='name textbox', placeholder = 'please input your name')
#         with gr.Column(scale = 5):
#             age_textbox = gr.Textbox(label='age textbox', placeholder = 'please input your age')
#     output_textbox = gr.Textbox(label='format textbox', placeholder = 'format content is:')
#     submit_button = gr.Button(value='submit!')
#     submit_button.click(fn=return_format_name,inputs = [name_textbox,age_textbox],outputs = output_textbox)

# if __name__ == '__main__':
#     demo.launch()

# def display_fruit(value):
#     return f'你选择的水果是{value}'

# import gradio as gr
# fruit_choices = ['苹果','鸭梨','香蕉']
# with gr.Blocks() as demo:
#     gr.HTML("<h1>Hello!请选择您的水果</h1>")
#     with gr.Row():
#         fruit_choice = gr.Dropdown(choices=fruit_choices,value = fruit_choices[0],interactive = True,label = '请选择一种水果')
#     text = gr.Textbox(label='你选择的水果是',placeholder = f'{fruit_choices[0]}')
#     fruit_choice.change(fn = display_fruit,inputs=fruit_choice,outputs = text)

# if __name__ == '__main__':
#     demo.launch()


# import gradio as gr
# import os

# files_class = ['.pdf','.doc','.docx']
# def display_file(value):
#     if value is None:
#         return '先上传文件'
#     file_extension = os.path.splitext(value)[1].lower()
#     if file_extension not in files_class:
#         return f'上传失败，你上传的文件后缀错误，我们需要的是{files_class},而你上传的是{file_extension}'
#     return f'你上传的{value}成功了'
# with gr.Blocks() as demo:
#     file_upload = gr.File(label=f'可以上传的文件类型是{files_class}')

#     output = gr.Textbox(label='上传文件结果',placeholder = '您还未上传文件捏')
#     file_upload.upload(fn = display_file,inputs=file_upload,outputs=output)

# if __name__ == '__main__':
#     demo.launch()


# import gradio as gr
# with gr.Blocks() as demo:
#     with gr.Tabs():
#         with gr.Tab("文生图"):
#             image = gr.Image()
#             prompt = gr.Textbox()

#         with gr.Tab("图像编辑"):
#             original = gr.Image()
#             reference = gr.Image()

# if __name__ == '__main__':
#     demo.launch()


import gradio as gr

def display_ip_adapter(control,slider):
    if control == '不使用ControlNet':
        img = gr.Image(type='pil',visible=False)
        sld = gr.Slider(minimum=0.0,maximum=2.0,value=slider,visible=False)
    else:
        img = gr.Image(type='pil',visible=True)
        sld = gr.Slider(minimum=0.0,maximum=2.0,value=slider,visible=True)

    return img,sld
    

with gr.Blocks() as demo:
    choices = gr.Radio(choices = ['使用ControlNet','不使用ControlNet'],label='请选择是否使用ControlNet',value='不使用ControlNet')
    slideBar = gr.Slider(minimum=0.0,maximum=2.0,value=1.0,visible=False)
    control_img = gr.Image(type='pil',visible=False)
    choices.change(fn=display_ip_adapter,inputs=[choices,slideBar],outputs=[control_img,slideBar])

if __name__ == '__main__':
    demo.launch()
