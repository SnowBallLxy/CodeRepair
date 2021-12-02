import time
# from repairer.data.err_example import ErrExample, CodeLine, ErrLine

# 关键字
keywords = [
    'int', 'float', 'double', 'char', 'void','auto','long','signed','unsigned','struct','typedef','union','enum','static','const',
    '#include', 'return','sizeof','#define',
]
ctrl_keywords=['if', 'for', 'while', 'do', 'else','switch','case','default','break','continue']
# 运算符
operators = [
    '=', '&', '<', '>', '++', '--', '+', '-', '*', '/', '>=', '<=', '!=','.','?',':','!','^','|','%','~','<<','>>','&&','||'
]
type=['int', 'float', 'double', 'char', 'void','auto','long','signed','unsigned','struct','typedef','union','enum','static','const']
# 分隔符
delimiters = ['(', ')', '{', '}', '[', ']', ',', '\"', '\'',';','\\']

words=set(keywords + ctrl_keywords + operators + delimiters)

class data_property():
    def __init__(self,set):
        return self

class ctrl_property():
    def __init__(self):
        return self

class property():
    def __init__(self):
        self.data=None
        self.ctrl=None
        return self