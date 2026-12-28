<img width="512" height="512" alt="vase_512" src="https://github.com/user-attachments/assets/ac0092e2-cfc1-4bd4-8b75-c28670d6be84" />存在的问题以及学到的一些东西
1、中文prompt不如英文prompt
2、多种controlnet条件下comtrolimg和scale的传递和定义
3、多并发环境下，存在list列表重复问题
4、做好规划，至少要有纸质的，防止前面写着写着，后面就忘了前期这么设计的想法
5、各种各样的raise Error

1、可变对象作为默认参数时，不会在每次调用函数时重新创建。
def test(mode=[]):
    mode.append('Canny')
    print(mode)

test()
test()
test()

['Canny']
['Canny', 'Canny']
['Canny', 'Canny', 'Canny']

结果展示：
一、通过SAM2.1分割和inpainting重新画花瓶的花

原图：

<img width="512" height="512" alt="vase_512" src="https://github.com/user-attachments/assets/2e77904d-14c2-4eae-97cb-51bcdd11d51e" />

修后图：

<img width="512" height="512" alt="vase_inpainting_with_diff_refer_blue_vase" src="https://github.com/user-attachments/assets/89626c0c-492a-4100-a98c-0cfb719f0bfb" />
<img width="512" height="512" alt="vase_inpainting_with_diff_refer_gold_vase" src="https://github.com/user-attachments/assets/2985e68e-216c-42fd-be69-86ca6a50339c" />
<img width="512" height="512" alt="vase_inpainting_with_diff_refer_red_vase" src="https://github.com/user-attachments/assets/b586b186-bfc4-41e8-b032-74b39b9a7f4f" />
<img width="512" height="512" alt="vase_inpainting_with_diff_refer_white_vase" src="https://github.com/user-attachments/assets/87cda6c9-8ade-4b89-a77b-0dafd4d07b6c" />
