# task 1 ----------------------------------------
# product 1
name1,quantity1,price1 = "Galaxy buds",12,89.99
# product 2 
name2,quantity2,price2 = "Smart Watch S",3,249.50
#product 3
name3,quantity3,price3 = "Power bank 20K",40,34.90
print(f"Product 1: {name1}, Quantity: {quantity1}, Price: ${price1:.2f}")
print(f"Product 2: {name2}, Quantity: {quantity2}, Price: ${price2:.2f}")
print(f"Product 3: {name3}, Quantity: {quantity3}, Price: ${price3:.2f}")
print("--------------------------------------")

while True:
    product_ID = input("Enter product ID: ")
    if product_ID.isdigit():
        product_ID = int(product_ID)
        break
    else:
        print("Invalid product ID. Please enter a number.")

if quantity1 <5:
    print(f"Product 1: {name1} is low in stock. Only {quantity1} left.")
else:
    print(f"Product 1: {name1} is in stock. Quantity: {quantity1}.")
if quantity2 <5:
    print(f"Product 2: {name2} is low in stock. Only {quantity2} left.")
else:
    print(f"Product 2: {name2} is in stock. Quantity: {quantity2}.")
if quantity3 <5:
    print(f"Product 3: {name3} is low in stock. Only {quantity3} left.")
else:
    print(f"Product 3: {name3} is in stock. Quantity: {quantity3}.")

# task 2 --------------------------
products = [
     {"name": "Galaxy buds", "quantity": 12, "price": 89.99, "Category": "Audio"},
     {"name": "Smart Watch S", "quantity": 3, "price": 249.50, "Category": "Wearable"},
     {"name": "Power bank 20K", "quantity": 40, "price": 34.90, "Category": "Accessory"}
]


print("--------------------------------------")
total_inventory_value = sum(product["quantity"] * product["price"] for product in products)

print("--------------------------------------")
print(f"Total inventory value: ${total_inventory_value:.2f}")
print("--------------------------------------")
print("Product details:")
for i, product in enumerate(products, start=1):
    product_value = product["quantity"] * product["price"]
    print(f"Product {i}: {product['name']}, Quantity: {product['quantity']}, Price: ${product['price']}, Category: {product['Category']}, Value: ${product_value:.2f}")

print("--------------------------------------")
print("Products with price greater than $50:")
def Filter_function(x):
    if x["price"]>50:
        return True
    else:
        return False
over_50_products = list(filter(Filter_function, products))
for x in over_50_products:
    print(f"Product: {x['name']}, Price: ${x['price']}, Category: {x['Category']}")

print("--------------------------------------")
sorted_list  = sorted(products, key = lambda x:x["price"], reverse = True)
print("Products sorted by price (high to low):")
for x in sorted_list:
    print(f"Product: {x['name']}, Price: ${x['price']}, Category: {x['Category']}")

# Task 3 --------------------------
class Product:
    def __init__(self, name, quantity, price, category):
        self.name = name
        self.quantity = quantity
        self.price = price
        self.category = category

    def __str__(self):
        return f"Product: {self.name}, Quantity: {self.quantity}, Price: ${self.price:.2f}, Category: {self.category}"
    def apply_discount(self, discount_percentage):
        discount_amount = self.price * (discount_percentage / 100)
        self.price -= discount_amount
        print(f"Discount of {discount_percentage}% applied. New price: ${self.price:.2f}")
class Electronics(Product):
    def __init__(self, name, quantity, price, category, warranty_months):
        super().__init__(name, quantity, price, category)
        self.warranty_months = warranty_months

    def __str__(self):
        return f"Product: {self.name}, Quantity: {self.quantity}, Price: ${self.price:.2f}, Category: {self.category}, Warranty: {self.warranty_months} months"
Electronics1 = Electronics("Smart Watch S", 3, 249.50, "Wearable", 24)
Electronics2 = Electronics("Galaxy buds", 12, 89.99, "Audio", 12)
print("--------------------------------------")
print(Electronics1)
print(Electronics2)