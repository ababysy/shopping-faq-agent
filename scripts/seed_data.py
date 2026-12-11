"""生成可复现的合成业务数据（商品/库存/客户/订单/FAQ）。

用法：
    python scripts/seed_data.py

输出到 data/seed/。固定随机种子 42，重复运行结果一致。
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = ROOT / "data" / "seed"
BASE_TIME = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
RNG = random.Random(42)

CATEGORIES: dict[str, list[str]] = {
    "女装": ["真丝衬衫", "羊毛针织衫", "高腰阔腿裤", "风衣外套", "碎花连衣裙", "棉麻半身裙", "短款羽绒服", "基础款T恤"],
    "男装": ["牛津纺衬衫", "纯棉圆领T恤", "修身牛仔裤", "休闲西装外套", "抓绒卫衣", "商务Polo衫", "轻量羽绒服", "工装长裤"],
    "鞋靴": ["小白鞋", "复古跑鞋", "切尔西靴", "乐福鞋", "帆布鞋", "厚底短靴", "凉拖", "登山靴"],
    "箱包": ["通勤托特包", "双肩背包", "链条小方包", "旅行登机箱", "帆布斜挎包", "手拿包", "电脑包", "腰包"],
    "配饰": ["羊毛围巾", "棒球帽", "真皮皮带", "太阳镜", "珍珠耳环", "简约手表", "针织手套", "真丝方巾"],
}
SKU_PREFIX = {"女装": "WOM", "男装": "MEN", "鞋靴": "SHO", "箱包": "BAG", "配饰": "ACC"}
PRICE_RANGES = {"女装": (129, 699), "男装": (99, 599), "鞋靴": (159, 799), "箱包": (129, 899), "配饰": (39, 399)}
MATERIALS = ["棉", "羊毛混纺", "真丝", "聚酯纤维", "牛皮", "帆布", "亚麻", "羽绒"]
FITS = ["修身", "宽松", "直筒", "短款", "长款", "常规"]
WAREHOUSES = ["华东仓", "华南仓", "华北仓"]

SURNAMES = ["李", "王", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴", "徐", "孙", "胡", "朱", "高", "林", "何", "郭", "马", "罗"]
GIVEN_NAMES = ["娜", "敏", "静", "丽", "强", "磊", "洋", "勇", "艳", "杰", "娟", "涛", "明", "超", "秀英", "霞", "平", "刚", "桂英", "芳", "鹏", "华", "红", "玉兰", "飞", "鑫", "雪", "晨", "浩然", "子涵"]
CITIES = ["上海", "北京", "杭州", "广州", "深圳", "成都", "武汉", "南京", "苏州", "西安", "重庆", "长沙"]
TAGS = ["价格敏感", "高频复购", "新客", "沉睡客户", "售后频繁", "母婴", "通勤", "运动", "品质偏好", "促销敏感"]

FAQ_DATA: dict[str, list[tuple[str, str, list[str]]]] = {
    "发货时效": [
        ("下单后多久发货", "现货商品在付款后48小时内发出；16:00前付款的订单仓库会尽量当天发出。预售商品以商品详情页标注的发货时间为准。", ["多久发货", "什么时候发货", "发货时间"]),
        ("节假日发货吗", "春节、国庆等法定节假日仓库轮休，发货会顺延1-3天，页面会提前公告。急件建议节前下单。", ["节假日发货", "过年发货吗"]),
        ("可以加急发货吗", "暂不支持付费加急。您可以在订单备注中说明，仓库会尽量优先处理，但不保证时效。", ["加急", "催发货"]),
        ("为什么还没发货", "常见原因是预售、缺货或地址异常。您可以在订单详情查看状态；超过承诺时间未发货，可申请催发货或退款。", ["还没发货", "一直不发货"]),
        ("发货后有通知吗", "发货后会通过短信或站内信推送快递单号，也可以在“我的订单”中查看物流。", ["发货通知", "快递单号"]),
    ],
    "物流配送": [
        ("发什么快递", "默认合作中通、圆通、韵达，系统按仓库和地址自动分配，暂不支持指定快递。", ["什么快递", "快递公司"]),
        ("可以指定快递吗", "普通订单不支持指定；偏远地区默认发邮政。若有特殊需求，请下单前联系客服确认。", ["指定快递", "发顺丰吗"]),
        ("多久能到", "江浙沪皖一般1-2天，其他地区3-5天，偏远地区5-7天，以物流实际更新为准。", ["几天到", "到货时间"]),
        ("偏远地区发货吗", "新疆、西藏、内蒙古部分地区发邮政，运费按页面显示；部分商品不支持配送，下单时会提示。", ["偏远地区", "新疆发货吗"]),
        ("可以改收货地址吗", "未发货可在订单详情修改一次；已发货请联系客服协助联系快递，能否改派以快递网点为准。", ["改地址", "换地址"]),
    ],
    "退换货": [
        ("支持七天无理由吗", "支持。签收后7天内，商品吊牌完好、不影响二次销售可申请；定制、贴身衣物等特殊商品除外。", ["七天无理由", "可以退吗"]),
        ("换货怎么操作", "在订单详情选择“申请售后-换货”，填写原因和尺码；审核通过后按提示寄回，仓库签收后发出新商品。", ["换货", "换尺码"]),
        ("退换货运费谁承担", "质量问题由商家承担来回运费；非质量问题（尺码不合、不喜欢）由买家承担寄回运费，有运费险的按保险赔付。", ["退货运费", "运费谁出"]),
        ("吊牌剪了还能退吗", "吊牌剪除或洗涤后视为影响二次销售，不支持七天无理由；质量问题仍可申请售后。", ["吊牌剪了", "洗过能退吗"]),
        ("质量有问题怎么办", "拍照或视频联系客服，描述问题并保留吊牌；确认后可退换、补偿或维修，运费由商家承担。", ["质量问题", "坏了怎么办"]),
        ("尺码不合适可以换货吗", "可以换货。请在订单详情选择“申请售后-换货”，填写需要的尺码；审核通过后按提示寄回，仓库签收后会尽快发出新尺码。质量问题运费由商家承担，非质量问题由买家承担寄回运费。", ["鞋子小了怎么办", "买大了能换吗", "衣服不合身怎么办", "尺码不合适怎么办", "可以换尺码吗", "鞋子挤脚怎么办", "偏小能换吗", "穿不上能换吗"]),
    ],
    "退款": [
        ("退款多久到账", "仓库签收并审核通过后1-3个工作日原路退回；银行或支付平台处理时间可能额外1-2天。", ["退款时间", "多久退款"]),
        ("退款失败怎么办", "常见原因是原支付账户异常。请在订单详情核对退款状态，或联系客服提供收款账户信息重新处理。", ["退款失败", "没收到退款"]),
        ("退款退到哪里", "原路退回至下单时的支付账户（微信、支付宝或银行卡）；组合支付按原比例退回。", ["退款方式", "退到哪里"]),
        ("可以部分退款吗", "可以。多件订单支持按商品申请部分退款；优惠券、满减按实际分摊金额退回。", ["部分退款", "退一件"]),
        ("退款进度怎么查", "在“我的订单-退款/售后”查看进度；超过3个工作日未到账可联系客服核查。", ["退款进度", "退款查询"]),
    ],
    "尺码材质": [
        ("尺码怎么选", "商品详情页有尺码表，建议按胸围或腰围选择；介于两个尺码之间建议选大一码。不确定可把身高体重发给客服。", ["尺码", "选多大"]),
        ("会起球吗", "羊毛或混纺面料轻微起球属正常现象，建议反面洗涤、使用毛球修剪器；严重起球可申请售后。", ["起球", "面料起球"]),
        ("怎么洗涤", "建议30℃以下手洗或轻柔机洗，反面洗涤，不可漂白，平铺阴干；具体以洗水标为准。", ["怎么洗", "洗涤方式"]),
        ("是什么面料", "面料成分在商品详情页“材质成分”中标注；不同颜色或批次可能有细微差异。", ["面料", "材质"]),
        ("有色差吗", "图片受光线和屏幕影响可能有轻微色差，以实物为准；色差明显可申请退换。", ["色差", "颜色不一样"]),
    ],
    "优惠活动": [
        ("优惠券怎么用", "在商品页或活动页领取，结算时选择可用优惠券；注意使用门槛、有效期和适用商品。", ["优惠券", "怎么用券"]),
        ("优惠券能叠加吗", "默认不与同类优惠券叠加，可与满减活动叠加的情况会在券面说明；以结算页为准。", ["叠加", "券能一起用吗"]),
        ("有价保吗", "支持7天价保。签收后7天内同商品降价可申请退差价；限时秒杀、直播间专属价除外。", ["价保", "降价退差价"]),
        ("满减怎么算", "按商品实付金额（不含运费）计算，跨店满减以活动规则为准；退款时按分摊金额退回。", ["满减", "满多少减"]),
        ("活动什么时候结束", "以活动页面倒计时和商品详情页为准；活动库存有限，售完即止。", ["活动时间", "什么时候结束"]),
    ],
    "发票": [
        ("可以开发票吗", "支持电子普通发票。下单时在备注填写“抬头+税号”，或联系客服补开。", ["开发票", "发票"]),
        ("开票要多久", "确认收货后3个工作日内开具，发送至您预留的邮箱；高峰期可能顺延。", ["开票时间", "多久开票"]),
        ("抬头开错了怎么办", "联系客服说明订单号和正确抬头，红冲后重新开具；已报销的发票请先确认财务要求。", ["抬头错了", "重开发票"]),
        ("有电子发票吗", "默认开具电子发票，与纸质发票具有同等效力；如需纸质专票请提前联系客服确认。", ["电子发票", "纸质发票"]),
        ("可以补开发票吗", "订单完成后90天内可申请补开；超过期限需提供订单信息由客服协助处理。", ["补开发票", "忘了开票"]),
    ],
    "账号订单": [
        ("怎么改地址", "未发货订单在“我的订单-修改地址”自助修改；已发货订单联系客服协助。", ["修改地址", "地址填错"]),
        ("怎么查订单", "进入“我的订单”按状态筛选；也可向客服提供订单号或下单手机号查询。", ["查订单", "订单查询"]),
        ("怎么绑定手机", "在“账号设置-手机号”验证后绑定；原手机号停用可通过客服人工验证。", ["绑定手机", "换手机号"]),
        ("怎么取消订单", "未发货订单可在订单详情取消，款项原路退回；已发货订单需拒收或申请退货。", ["取消订单", "不想要了"]),
        ("积分怎么用", "积分可在积分商城兑换优惠券或礼品，100积分抵1元（以活动页为准）；退款订单积分会扣回。", ["积分", "积分兑换"]),
    ],
}


def _price(rng: random.Random, category: str) -> float:
    low, high = PRICE_RANGES[category]
    return float(rng.randrange(low // 10, high // 10 + 1) * 10 + 9)


def build_seed_data() -> dict[str, list[dict]]:
    rng = random.Random(42)

    products: list[dict] = []
    sku_index = 0
    for category, names in CATEGORIES.items():
        for name in names:
            sku_index += 1
            sku = f"{SKU_PREFIX[category]}-{sku_index:03d}"
            products.append(
                {
                    "sku": sku,
                    "name": name,
                    "category": category,
                    "price": _price(rng, category),
                    "description": f"{category} · {name}。{rng.choice(MATERIALS)}材质，{rng.choice(FITS)}版型，支持7天无理由退换。",
                    "status": "on_sale",
                }
            )

    inventory: list[dict] = []
    for index, product in enumerate(products):
        for warehouse_index, warehouse in enumerate(WAREHOUSES):
            if index < 10 and warehouse_index == 0:
                quantity = rng.randint(3, 8)          # 10 个低库存 SKU
            elif 10 <= index < 13:
                quantity = 0                           # 3 个缺货 SKU
            else:
                quantity = rng.randint(15, 120)
            inventory.append(
                {
                    "sku": product["sku"],
                    "warehouse": warehouse,
                    "quantity": quantity,
                    "safety_stock": rng.choice([10, 12, 15, 20]),
                    "updated_at": (BASE_TIME - timedelta(days=rng.randint(0, 3))).isoformat(),
                }
            )

    customers: list[dict] = []
    for index in range(200):
        name = rng.choice(SURNAMES) + rng.choice(GIVEN_NAMES)
        phone = f"138{index + 1:08d}"
        member_level = rng.choices(
            ["普通", "银卡", "金卡", "黑卡"], weights=[60, 25, 12, 3], k=1
        )[0]
        tags = rng.sample(TAGS, k=rng.randint(0, 3))
        if index < 5:
            tags = list(dict.fromkeys(tags + ["高频复购"]))
        elif index < 10:
            tags = list(dict.fromkeys(tags + ["价格敏感"]))
        elif index < 15:
            tags = list(dict.fromkeys(tags + ["售后频繁"]))
        customers.append(
            {
                "name": name,
                "phone_masked": f"138****{phone[-4:]}",
                "phone_tail": phone[-4:],
                "member_level": member_level,
                "tags": tags,
                "created_at": (BASE_TIME - timedelta(days=rng.randint(30, 730))).isoformat(),
            }
        )

    weights = [5 if index < 20 else 1 for index in range(len(customers))]
    orders: list[dict] = []
    for index in range(500):
        customer = rng.choices(customers, weights=weights, k=1)[0]
        status = rng.choices(
            ["已完成", "已发货", "待发货", "待付款", "已退款"],
            weights=[60, 15, 10, 8, 7],
            k=1,
        )[0]
        selected = rng.sample(products, k=rng.randint(1, 3))
        items = []
        total = 0.0
        for product in selected:
            quantity = rng.randint(1, 3)
            line_total = quantity * product["price"]
            total += line_total
            items.append(
                {
                    "sku": product["sku"],
                    "quantity": quantity,
                    "unit_price": product["price"],
                }
            )
        created_at = BASE_TIME - timedelta(
            days=rng.randint(0, 89),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )
        orders.append(
            {
                "order_no": f"SO2026{index + 1:06d}",
                "customer_phone_masked": customer["phone_masked"],
                "status": status,
                "total_amount": round(total, 2),
                "shipping_city": rng.choice(CITIES),
                "created_at": created_at.isoformat(),
                "items": items,
            }
        )

    # 演示订单：确保第一条可查物流、第二条待发货、第三条已完成
    demo_overrides = {
        "SO2026000001": ("已发货", 2),
        "SO2026000002": ("待发货", 1),
        "SO2026000003": ("已完成", 10),
    }
    for order in orders:
        override = demo_overrides.get(order["order_no"])
        if override:
            order["status"] = override[0]
            order["created_at"] = (BASE_TIME - timedelta(days=override[1])).isoformat()

    faqs: list[dict] = []
    faq_id = 0
    for category, entries in FAQ_DATA.items():
        for question, answer, aliases in entries:
            faq_id += 1
            faqs.append(
                {
                    "id": faq_id,
                    "question": question,
                    "answer": answer,
                    "category": category,
                    "aliases": aliases,
                    "source": "policy",
                }
            )

    return {
        "products": products,
        "inventory": inventory,
        "customers": customers,
        "orders": orders,
        "faq_seed": faqs,
    }


def main() -> None:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    data = build_seed_data()
    for name, rows in data.items():
        path = SEED_DIR / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
