"""Render the locked two-slot experiment from the measured bank.json, no model fitting."""
import io
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .audit import HERE,pin

ink = '#142F40'
muted = '#49616F'
teal = '#007961'
blue = '#2957A4'
line = '#D2E0E4'
im = Image.new('RGB',(1540,1010),'#F3F7F8')
d = ImageDraw.Draw(im)


def word(x,y,msg,size=26,color=ink,bold=False,anchor='lm',width=1500):
    font = ImageFont.truetype(str(Path('C:/Windows/Fonts')/('msyhbd.ttc' if bold else 'msyh.ttc')),size)
    bounds = d.textbbox((x,y),msg,font=font,anchor=anchor)
    assert bounds[0]>=0 and bounds[2]<=1540 and bounds[2]-bounds[0]<=width,msg
    d.text((x,y),msg,font=font,anchor=anchor,fill=color)


def main():
    data = json.loads((HERE/'bank.json').read_bytes())['by_split']
    word(65,66,'误差出现后，什么时候该换一条规律？',47,ink,True)
    word(67,129,'连续转弯小球  /  不提供事件时刻或原因  /  两个记忆位置：当前转角和上一个转角',26,muted)
    d.rounded_rectangle((44,184,749,859),22,fill='white')
    d.rounded_rectangle((779,184,1496,859),22,fill='white')
    word(82,243,'01   发生了什么，模型就换规则吗？',31,ink,True,width=640)
    word(82,304,'外推测试：事件起 12 帧内，至少换一次的比例',24,muted)
    for i,(key,tag) in enumerate([('stable','稳定运动'),('outlier','一帧画面错误'),
                            ('impulse','一次外力'),('switch','持续改换转角')]):
        y = 377+108*i
        v = data['shift']['events'][key]
        color = teal if key=='switch' else blue
        word(83,y,tag,27)
        word(705,y,f'{v:.2%}',29,color,True,'rm')
        d.rounded_rectangle((84,y+32,704,y+54),9,fill='#E9F0F3')
        if v>0:
            d.rounded_rectangle((84,y+32,84+620*v,y+54),8,fill=color)
    word(82,804,'换规则是记忆写入事件，不等于输出了原因标签。',23,muted)
    word(815,243,'02   旧规律回来，能快多少？',31,ink,True)
    word(815,304,'中间相隔 40 帧，比较平均恢复时间差（帧）',24,muted)
    x = lambda v:1032+v*645
    for tick in (0,.2,.4,.6):
        xx = x(tick)
        d.line((xx,369,xx,733),fill=line,width=2)
        word(xx,352,f'{tick:g}',20,muted,anchor='mm')
    for i,(key,tag) in enumerate([('swapped_delay','仅调换早期规律'),('blank_delay','擦除旧规律'),('first_delay','只存开场规律')]):
        y = 413+i*125
        word(815,y+20,tag,23,width=205)
        for j,(label,color) in enumerate([('test',blue),('shift',teal)]):
            val,lo,hi = data[label]['long']['gain'][key]
            yy = y+40*j
            d.line((x(lo),yy,x(hi),yy),fill=color,width=5)
            d.ellipse((x(val)-9,yy-9,x(val)+9,yy+9),fill=color)
            word(x(lo)-14,yy,f'{val:.3f}',21,color,True,'rm')
    word(815,779,'●  同分布',24,blue,True)
    word(985,779,'●  外推',24,teal,True)
    word(815,819,'横线为配对 95% 区间；正值表示保留正确历史更快。',22,muted)
    word(65,913,'每个分布、每项测试 512 个独立世界，三个模型先在同一世界内平均。外推只改运动与成像参数。',25,ink)
    word(65,961,'恢复：首次连续三次预测的每轴 RMSE 均低于 0.5 像素；超过搜索窗口记 8 帧。数据：bank.json',23,muted)
    buf = io.BytesIO()
    im.save(buf,format='PNG')
    pin(HERE/'evidence.png',buf.getvalue())
    with Image.open(HERE/'evidence.png') as r:
        assert r.size==im.size
        r.verify()


if __name__=='__main__':
    main()
