"""Render the first locked pair and measured statistics without inventing predicted video."""
import io
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .audit import HERE,pin
from .demo import first_pair
from .worlds import render

W,H=1600,1180
bg='#F1F5F7'
ink='#152C40'
minor='#496278'
teal='#087460'
coral='#B6442B'
blue='#215AB3'
canvas=Image.new('RGB',(W,H),bg)
draw=ImageDraw.Draw(canvas)
fontdir=Path('C:/Windows/Fonts')


def text(x,y,s,size=24,color=ink,bold=False,center=False,limit=None):
    f=ImageFont.truetype(str(fontdir/('msyhbd.ttc' if bold else 'msyh.ttc')),size)
    args=dict(font=f,anchor='mm' if center else 'lm')
    bounds=draw.textbbox((x,y),s,**args)
    assert bounds[0]>=0 and bounds[1]>=0 and bounds[2]<W and bounds[3]<H, (s,bounds)
    if limit:
        assert bounds[2]-bounds[0]<=limit,(s,bounds)
    draw.text((x,y),s,fill=color,**args)


def panel(box,fill='white'):
    draw.rounded_rectangle(box,radius=23,fill=fill)


def run():
    frames,pos=first_pair()
    data=json.loads((HERE/'summary.json').read_bytes())['groups']
    text(60,59,'三帧画面相同，预测会跟着哪段经历走？',47,ink,True)
    text(62,125,'WideMJEPA   /   冻结底座 + 循环状态模块     ·     1,024 对合成世界，3 套权重，先预测后评分',26,minor)
    panel((46,178,1554,650))
    panel((811,196,1339,631),'#E0F4ED')
    text(448,229,'不同的历史',28,ink,True,True)
    text(1075,229,'逐像素相同的最后三帧',27,teal,True,True)
    text(1440,229,'真实未来',27,coral,True,True)
    positions=[182,356,530,704,901,1075,1249,1440]
    for i,img in enumerate(frames+[render(pos)]):
        x=positions[i]
        for j in range(2):
            arr=(img[j,0].numpy()*255).round().astype('uint8')
            tile=Image.fromarray(arr).convert('RGB').resize((150,150),Image.Resampling.NEAREST)
            canvas.paste(tile,(x-75,271+166*j))
        text(x,610,['−6','−5','−4','−3','−2','−1','0','+4'][i],23,
             teal if 4<=i<=6 else minor,True,True)
    for j,name in enumerate(['A','B']):
        text(78,346+166*j,name,29,minor,True,True)
    text(60,688,'示例取主检验第 0 对。右侧为模拟器生成的真实结局，不是解码出来的预测图。',23,minor)
    panel((46,732,772,1101))
    panel((798,732,1554,1101))
    text(78,779,'①  交换记忆，预测也随之交换',30,ink,True)
    text(78,826,'四步后的整对配对正确率，平局记一半',22,minor)
    for j,(name,label,col) in enumerate([('keep','保留',teal),('clear','清空',minor),('swap','交换',coral)]):
        v=data['carry4']['all'][name]['match']
        y=890+j*72
        text(80,y,label,27,ink,True)
        draw.rounded_rectangle((185,y-13,589,y+13),10,fill=bg)
        draw.rounded_rectangle((185,y-13,185+round(404*v),y+13),min(10,int(202*v)),fill=col)
        text(617,y,f'{100*v:.2f}%',27,col,True)
    text(830,779,'②  断观后，内部需要推进几步？',30,ink,True)
    text(830,826,'同一第 4 步目标  /  表征误差 × 1,000，越低越好',22,minor)
    v=[1000*data['blind4']['all']['tick'+str(i)]['mse'] for i in range(12)]
    pts=[(869+i*57,1036-155*val/max(v)) for i,val in enumerate(v)]
    draw.line([(855,1036),(1515,1036)],fill='#B9C8D3',width=2)
    draw.line(pts,fill=blue,width=4)
    for i,(x,y) in enumerate(pts):
        radius=9 if i==4 else 5
        col=teal if i==4 else blue
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=col)
        text(x,1062,str(i),20,col if i==4 else minor,True,True)
    t=v.index(min(v))
    text(pts[t][0],pts[t][1]-48,f'最低 {min(v):.2f}',23,teal,True,True)
    text(60,1142,'边界：这是受控合成实验。运动在遮挡中突然反向时，未重新观测的旧状态会误导预测。',24,minor)
    buf=io.BytesIO()
    canvas.save(buf,format='PNG')
    pin(HERE/'evidence.png',buf.getvalue())
    with Image.open(HERE/'evidence.png') as p:
        p.load()
        assert p.size==(W,H)
        for i,x in enumerate(positions):
            a,b=[p.crop((x-75,y,x+75,y+150)).tobytes() for y in (271,437)]
            assert (a==b)==(i in [4,5,6])
    print('pixels checked: 8 columns x 2 rows; only the final three observations match')


if __name__=='__main__':
    run()
