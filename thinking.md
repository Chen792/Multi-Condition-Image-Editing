存在的问题以及学到的一些东西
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
