import re
import sys
import getopt
import os

# token比较大的分类
TOKEN_STYLE = [
    'KEY_WORD', 'IDENTIFIER', 'DIGIT_CONSTANT',
    'OPERATOR', 'SEPARATOR', 'STRING_CONSTANT','LIB'
]

# 将关键字、运算符、分隔符进行具体化
DETAIL_TOKEN_STYLE = {
    'include': 'INCLUDE',
    'define':'DEFINE',
    'auto':'AUTO',
    'void': 'VOID',
    'int': 'INT',
    'float': 'FLOAT',
    'char': 'CHAR',
    'double': 'DOUBLE',
    'long':'LONG',
    'signed':'SIGNED',
    'unsigned':'UNSIGNED',
    'struct':'STRUCT',
    'typedef':'TYPEDEF',
    'union':'UNION',
    'enum':'ENUM',
    'static':'STATIC',
    'const':'CONST',
    'switch':'SWITCH',
    'case':'CASE',
    'default':'DEFAULT',
    'break':'BREAK',
    'continue':'CONTINUE',
    'for': 'FOR',
    'if': 'IF',
    'else': 'ELSE',
    'while': 'WHILE',
    'do': 'DO',
    'return': 'RETURN',
    'sizeof':'SIZEOF',
    '!':'NOT',
    '=': 'ASSIGN',
    '&': 'ADDRESS',
    '|':'OR',
    '^':'XOR',
    '<': 'LT',
    '>': 'GT',
    '++': 'SELF_PLUS',
    '--': 'SELF_MINUS',
    '+': 'PLUS',
    '-': 'MINUS',
    '*': 'MUL',
    '/': 'DIV',
    '>=': 'GET',
    '<=': 'LET',
    '.':'POINT',
    '?':'QUERY',
    ':':'COLON',
    '%':'MOD',
    '<<':'LSHIFT',
    '>>':'RSHIFT',
    '~':'COMPL',
    '&&':'ANDAND',
    '||':'OROR',
    '(': 'LL_BRACKET',
    ')': 'RL_BRACKET',
    '{': 'LB_BRACKET',
    '}': 'RB_BRACKET',
    '[': 'LM_BRACKET',
    ']': 'RM_BRACKET',
    ',': 'COMMA',
    '"': 'DOUBLE_QUOTE',
    '\'': 'QUOTE',
    ';': 'SEMICOLON',
    '#': 'SHARP',
    '\\':'\\'
}

# 关键字
keywords = [
    ['int', 'float', 'double', 'char', 'void','auto','long','signed','unsigned','struct','typedef','union','enum','static','const'],
    ['if', 'for', 'while', 'do', 'else','switch','case','default','break','continue'], ['include', 'return','sizeof','define'],
]

# 运算符
operators = [
    '=', '&', '<', '>', '++', '--', '+', '-', '*', '/', '>=', '<=', '!=','.','?',':','!','^','|','%','~','<<','>>','&&','||'
]

# 分隔符
delimiters = ['(', ')', '{', '}', '[', ']', ',', '\"', '\'',';','\\']

# c文件名字
file_name = None

# 文件内容
call_set=set(open("."+os.sep+"cpp_functions.txt",'r').read().split('\n'))

class Token(object):
    '''记录分析出来的单词'''

    def __init__(self, type_index, value):
        self.type = DETAIL_TOKEN_STYLE[value] if (
            type_index == 0 or type_index == 3 or type_index == 4
        ) else TOKEN_STYLE[type_index]
        self.value = value
    def __str__(self):
        return self.type+' '+self.value
    def __eq__(self, other):
        if self.type==other.type and self.value==other.value:
            return True
        else:
            return False

class Lexer(object):
    '''词法分析器'''

    def __init__(self,content):
        # 用来保存词法分析出来的结果
        self.content=content
        self.tokens = []
        self.identifier=[]
        self.variable=[]
        self.function=[]

    # 判断是否是空白字符
    def is_blank(self, index):
        return (
            self.content[index] == ' ' or
            self.content[index] == '\t' or
            self.content[index] == '\n' or
            self.content[index] == '\r'
        )

    # 跳过空白字符
    def skip_blank(self, index):
        while index < len(self.content) and self.is_blank(index):
            index += 1
        return index
    def skip_blank2(self, index):
        while index > 0 and self.is_blank(index):
            index -= 1
        return index

    # 打印
    def print_log(self, style, value):
        print("(%s, %s)" % (style, value))

    # 判断是否是关键字
    def is_keyword(self, value):
        for item in keywords:
            if value in item:
                return True
        return False

    # 词法分析主程序
    def main(self):
        i = 0
        while i < len(self.content):
            i = self.skip_blank(i)
            # 如果是引入头文件，还有一种可能是16进制数，这里先不判断
            if self.content[i] == '#':
                #self.print_log( '分隔符', self.content[ i ] )
                self.tokens.append(Token(4, self.content[i]))
                i = self.skip_blank(i + 1)
                # 分析这一引入头文件
                while i < len(self.content):
                    # 匹配"include"
                    if re.match('include', self.content[i:]):
                        # self.print_log( '关键字', 'include' )
                        self.tokens.append(Token(0, 'include'))
                        i = self.skip_blank(i + 7)
                    if re.match('define', self.content[i:]):
                        # self.print_log( '关键字', 'include' )
                        self.tokens.append(Token(0, 'define'))
                        i = self.skip_blank(i + 6)
                        break
                    # 匹配"或者<
                    elif self.content[i] == '\"' or self.content[i] == '<':
                        # self.print_log( '分隔符', self.content[ i ] )
                        self.tokens.append(Token(4, self.content[i]))
                        i = self.skip_blank(i + 1)
                        close_flag = '\"' if self.content[i] == '\"' else '>'
                        # 找到include的头文件
                        lib = ''
                        while self.content[i] != close_flag:
                            lib += self.content[i]
                            i += 1
                        # self.print_log( '标识符', lib )
                        self.tokens.append(Token(6, lib))
                        # 跳出循环后，很显然找到close_flog
                        # self.print_log( '分隔符', close_flag )
                        self.tokens.append(Token(4, close_flag))
                        i = self.skip_blank(i + 1)
                        break
                    else:
                        print ('include error!')
                        exit()
            # 如果是字母或者是以下划线开头
            elif self.content[i].isalpha() or self.content[i] == '_':
                # 找到该字符串
                temp = ''
                while i < len(self.content) and (
                        self.content[i].isalpha() or
                        self.content[i] == '_' or
                        self.content[i].isdigit()):
                    temp += self.content[i]
                    i += 1
                # 判断该字符串
                if self.is_keyword(temp):
                    # self.print_log( '关键字', temp )
                    self.tokens.append(Token(0, temp))
                else:
                    # self.print_log( '标识符', temp )
                    self.tokens.append(Token(1, temp))
                    self.identifier.append(Token(1, temp))
                i = self.skip_blank(i)
            # 如果是数字开头
            elif self.content[i].isdigit():
                temp = ''
                while i < len(self.content):
                    if self.content[i].isdigit() or (
                            self.content[i] == '.' and self.content[i + 1].isdigit()):
                        temp += self.content[i]
                        i += 1
                    elif not self.content[i].isdigit():
                        if self.content[i] == '.':
                            print ('float number error!')
                            exit()
                        else:
                            break
                # self.print_log( '常量' , temp )
                self.tokens.append(Token(2, temp))
                i = self.skip_blank(i)
            # 如果是分隔符
            elif self.content[i] in delimiters:
                # self.print_log( '分隔符', self.content[ i ] )
                self.tokens.append(Token(4, self.content[i]))
                # 如果是字符串常量
                if self.content[i] == '\"':
                    i += 1
                    temp = ''
                    while i < len(self.content):
                        if self.content[i] != '\"':
                            temp += self.content[i]
                            i += 1
                        else:
                            if self.content[i-1]=='\\' :
                                temp+='\"'
                                i+=1
                            else:
                                break
                    else:
                        print ('error:lack of \"')
                        return 0
                    # self.print_log( '常量' , temp )
                    self.tokens.append(Token(5, temp))
                    # self.print_log( '分隔符' , '\"' )
                    self.tokens.append(Token(4, '\"'))
                if self.content[i] == '\'':
                    i += 1
                    temp = ''
                    while i < len(self.content):
                        if self.content[i] != '\'':
                            temp += self.content[i]
                            i += 1
                        else:
                            break
                    else:
                        print ('error:lack of \'')
                        exit()
                    # self.print_log( '常量' , temp )
                    self.tokens.append(Token(5, temp))
                    # self.print_log( '分隔符' , '\"' )
                    self.tokens.append(Token(4, '\''))
                i = self.skip_blank(i + 1)
            # 如果是运算符
            elif self.content[i] in operators:
                # 如果是++或者--
                if (self.content[i] == '+' or self.content[i] == '-') and (
                        self.content[i + 1] == self.content[i]):
                    # self.print_log( '运算符', self.content[ i ] * 2 )
                    self.tokens.append(Token(3, self.content[i] * 2))
                    i = self.skip_blank(i + 2)
                # 如果是>=或者<=
                elif (self.content[i] == '>' or self.content[i] == '<') and self.content[i + 1] == '=':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '='))
                    i = self.skip_blank(i + 2)
                elif (self.content[i] == '>') and self.content[i + 1] == '>':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '>'))
                    i = self.skip_blank(i + 2)
                elif (self.content[i] =='<') and self.content[i + 1] == '<':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '<'))
                    i = self.skip_blank(i + 2)
                elif (self.content[i] =='<') and self.content[i + 1] == '<':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '<'))
                    i = self.skip_blank(i + 2)
                elif (self.content[i] =='&') and self.content[i + 1] == '&':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '&'))
                    i = self.skip_blank(i + 2)
                elif (self.content[i] =='|') and self.content[i + 1] == '|':
                    # self.print_log( '运算符', self.content[ i ] + '=' )
                    self.tokens.append(Token(3, self.content[i] + '|'))
                    i = self.skip_blank(i + 2)
                # 其他
                else:
                    # self.print_log( '运算符', self.content[ i ] )
                    self.tokens.append(Token(3, self.content[i]))
                    i = self.skip_blank(i + 1)
        return 1
    def get_varaible(self):
        func=[]
        for i,token in enumerate(self.tokens):
            if token.type == 'IDENTIFIER' and self.tokens[i+1].value != '(':
                if token not in self.variable and token.value not in call_set:
                    self.variable.append(token)
            if token.type == 'IDENTIFIER' and self.tokens[i + 1].value == '(':
                if token not in func and token.value not in call_set:
                    func.append(token)

        return self.variable ,func

def lexer(content):
    lexer = Lexer(content)
    lexer.main()
    for token in lexer.tokens:
        print ('(%s, %s)' % (token.type, token.value))
    return




if __name__ == '__main__':
    try:
        opts, argvs = getopt.getopt(sys.argv[1:], 's:lpah', ['help'])
    except:
        print (__doc__)
        exit()

    for opt, argv in opts:
        if opt in ['-h', '--h', '--help']:
            print (__doc__)
            exit()
        elif opt == '-s':
            file_name = argv.split('.')[0]
            source_file = open(argv, 'r')
            content = source_file.read()
        elif opt == '-l':
            lexer()
